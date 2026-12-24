"""Local-only Cohere Transcribe 2.0 MLX long-window refiner and causal window accumulator.

Strict guarantees:
  - Zero network calls: loads strictly from explicit local snapshot and quantized cache directories.
  - Per-call cancellation via non-reusable threading.Event; never maps cancelled/error to ok/empty.
  - Caps MLX Metal allocator cache at 512 MiB to coexist with Hy-MT3 on unified memory.
"""

from __future__ import annotations

from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from itertools import count
import json
from pathlib import Path
import threading
import time
from typing import Literal

import numpy as np

RATE = 16000
MAX_CACHE_LIMIT_MB = 512
REQUIRED_SNAPSHOT_FILES = ("config.json", "processor_config.json", "tokenizer.json", "model.safetensors")

RefinerStatus = Literal["ok", "empty", "cancelled", "error"]


@dataclass(frozen=True)
class RefinerResult:
    status: RefinerStatus
    text: str
    enc_ms: float
    dec_ms: float
    total_ms: float
    num_tokens: int
    error: str | None = None


@dataclass(frozen=True)
class RefinerWindow:
    window_id: int
    segment_ids: tuple[int, ...]
    start_sample: int
    end_sample: int
    nemo_ja: str
    samples: np.ndarray


@dataclass(frozen=True)
class _BufferedSegment:
    segment_id: int
    start_sample: int
    end_sample: int
    nemo_ja: str
    samples: np.ndarray


class RefinerWindowAccumulator:
    """Causal rolling accumulator packing finalized owned-PCM segments into 8–16s windows."""

    def __init__(
        self,
        *,
        min_window_s: float = 8.0,
        max_window_s: float = 16.0,
        force_min_s: float = 2.0,
        sample_rate: int = RATE,
    ) -> None:
        if min_window_s <= 0 or max_window_s < min_window_s:
            raise ValueError("RefinerWindowAccumulator requires 0 < min_window_s <= max_window_s")
        if force_min_s <= 0 or force_min_s > max_window_s:
            raise ValueError("RefinerWindowAccumulator requires 0 < force_min_s <= max_window_s")
        self.sample_rate = int(sample_rate)
        self.min_window_samples = int(round(min_window_s * self.sample_rate))
        self.max_window_samples = int(round(max_window_s * self.sample_rate))
        self.force_min_samples = int(round(force_min_s * self.sample_rate))
        self._segments: deque[_BufferedSegment] = deque()
        self._total_samples = 0
        self._window_ids = count(1)

    @property
    def buffered_samples(self) -> int:
        return self._total_samples

    def clear(self) -> None:
        self._segments.clear()
        self._total_samples = 0

    def append(
        self,
        segment_id: int,
        start_sample: int,
        end_sample: int,
        nemo_ja: str,
        pcm: np.ndarray,
    ) -> None:
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            return
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        owned_start = int(start_sample)
        owned_end = int(end_sample)
        # Keep causal ordering; if a chunk arrives after a seek/gap backward or overlap, reset buffer cleanly.
        if self._segments and owned_start < self._segments[-1].end_sample:
            self.clear()
        # Trim oversized single segment to the trailing max_window_samples while preserving end alignment.
        if arr.size > self.max_window_samples:
            drop = arr.size - self.max_window_samples
            arr = np.ascontiguousarray(arr[drop:], dtype=np.float32)
            owned_start = max(owned_start, owned_end - int(arr.size))
        self._segments.append(_BufferedSegment(int(segment_id), owned_start, owned_end, str(nemo_ja), arr.copy()))
        self._total_samples += int(arr.size)
        # Evict oldest segments until total buffered audio fits within max_window_samples.
        while len(self._segments) > 1 and self._total_samples > self.max_window_samples:
            oldest = self._segments.popleft()
            self._total_samples -= int(oldest.samples.size)

    def pop_ready(self, *, force: bool = False) -> RefinerWindow | None:
        if not self._segments:
            return None
        threshold = self.force_min_samples if force else self.min_window_samples
        if self._total_samples < threshold:
            return None
        segs = list(self._segments)
        self._segments.clear()
        self._total_samples = 0
        samples = np.concatenate([s.samples for s in segs]).astype(np.float32, copy=False)
        if samples.size > self.max_window_samples:
            drop = samples.size - self.max_window_samples
            samples = np.ascontiguousarray(samples[drop:], dtype=np.float32)
            start_sample = max(segs[0].start_sample, segs[-1].end_sample - int(samples.size))
        else:
            start_sample = segs[0].start_sample
        return RefinerWindow(
            window_id=next(self._window_ids),
            segment_ids=tuple(s.segment_id for s in segs),
            start_sample=start_sample,
            end_sample=segs[-1].end_sample,
            nemo_ja="".join(s.nemo_ja for s in segs),
            samples=samples,
        )


def quant_cache_filename(
    snapshot_dir: Path,
    quant_mode: str,
    compute_dtype_name: str,
) -> str:
    """Mirror mlx_model._quant_cache_path naming for asset receipt verification."""
    if snapshot_dir.parent.name == "snapshots" and snapshot_dir.parent.parent.name:
        model_dir_name = f"{snapshot_dir.parent.parent.name}_{snapshot_dir.name[:12]}"
    else:
        model_dir_name = snapshot_dir.name
    dtype_tag = "_fp16" if compute_dtype_name == "float16" else ""
    return f"{model_dir_name}_{quant_mode}{dtype_tag}_v1.safetensors"


class CohereLongWindowRefiner:
    """Offline/idle-slot MLX Cohere Transcribe 2.0 refiner bound strictly to mt_pool."""

    def __init__(
        self,
        snapshot_dir: Path,
        quant_cache_dir: Path | None,
        *,
        quant_mode: str = "q4",
        compute_dtype: str = "float16",
        language: str = "ja",
        transcript_mode: str = "verbatim",
        cache_limit_mb: int = MAX_CACHE_LIMIT_MB,
        init_kv_cache_len: int = 80,
    ) -> None:
        import mlx.core as mx

        from .features import NativeMelFeatureExtractor
        from .mlx_model import QUANT_MODES, CohereAsrV2MLXModel
        from .tokenizer import SimpleTokenizer

        root = Path(snapshot_dir)
        missing = [f for f in REQUIRED_SNAPSHOT_FILES if not (root / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Cohere snapshot missing required files: {missing}")
        if quant_mode not in QUANT_MODES:
            raise ValueError(f"Unsupported Cohere quant_mode: {quant_mode!r}")
        if compute_dtype == "float16":
            mx_dtype = mx.float16
        elif compute_dtype == "bfloat16":
            mx_dtype = mx.bfloat16
        else:
            raise ValueError(f"Unsupported Cohere compute_dtype: {compute_dtype!r}")

        self._mx = mx
        self.snapshot_dir = root
        self.quant_cache_dir = Path(quant_cache_dir) if quant_cache_dir is not None else None
        self.quant_mode = quant_mode
        self.compute_dtype = compute_dtype
        self.language = language
        self.transcript_mode = transcript_mode
        self._cache_limit_bytes = max(1, min(int(cache_limit_mb), MAX_CACHE_LIMIT_MB)) * 1024 * 1024
        mx.set_cache_limit(self._cache_limit_bytes)

        proc_cfg = json.loads((root / "processor_config.json").read_text(encoding="utf-8"))
        self._prompt_template: list[str] = proc_cfg.get(
            "prompt_template",
            ["\u2581", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"],
        )
        self.feature_extractor = NativeMelFeatureExtractor.from_model_dir(
            root, backend="mlx", compute_dtype=mx_dtype
        )
        self.tokenizer = SimpleTokenizer(root / "tokenizer.json")
        self._prompt_ids = self._build_prompt_ids(language, transcript_mode)
        self.model = CohereAsrV2MLXModel(
            root,
            cache_limit_mb=max(1, min(int(cache_limit_mb), MAX_CACHE_LIMIT_MB)),
            init_kv_cache_len=init_kv_cache_len,
            quant_mode=quant_mode,
            compute_dtype=mx_dtype,
            quant_cache_dir=self.quant_cache_dir,
        )
        self._closed = False

    def _build_prompt_ids(self, language: str, transcript_mode: str) -> list[int]:
        ids: list[int] = []
        for tmpl in self._prompt_template:
            tok = tmpl.format(language=language, transcript_mode=transcript_mode)
            tid = self.tokenizer.token_to_id(tok)
            if tid is None:
                raise ValueError(f"Unknown Cohere prompt token: {tok!r}")
            ids.append(int(tid))
        return ids

    def refine(
        self,
        samples: np.ndarray,
        *,
        cancel_event: threading.Event | None = None,
        max_new_tokens: int = 256,
    ) -> RefinerResult:
        t0 = time.perf_counter()
        if self._closed or self.model is None:
            return RefinerResult("error", "", 0.0, 0.0, 0.0, 0, error="refiner_closed")
        if cancel_event is not None and cancel_event.is_set():
            return RefinerResult("cancelled", "", 0.0, 0.0, (time.perf_counter() - t0) * 1e3, 0)
        wav = np.asarray(samples, dtype=np.float32)
        if wav.ndim != 1 or wav.size == 0 or not np.all(np.isfinite(wav)):
            return RefinerResult("error", "", 0.0, 0.0, (time.perf_counter() - t0) * 1e3, 0, error="invalid_waveform")
        if wav.size < 160:
            return RefinerResult("error", "", 0.0, 0.0, (time.perf_counter() - t0) * 1e3, 0, error="waveform_too_short")

        mx = self._mx
        try:
            mx.set_cache_limit(self._cache_limit_bytes)
            input_features, valid_len = self.feature_extractor.extract(wav)
            if cancel_event is not None and cancel_event.is_set():
                return RefinerResult("cancelled", "", 0.0, 0.0, (time.perf_counter() - t0) * 1e3, 0)
            t_enc0 = time.perf_counter()
            cross_kv = self.model.encode(input_features, valid_len=valid_len)
            mx.eval(*[arr for kv in cross_kv for arr in kv])
            enc_ms = (time.perf_counter() - t_enc0) * 1e3
            if cancel_event is not None and cancel_event.is_set():
                del cross_kv, input_features
                return RefinerResult("cancelled", "", enc_ms, 0.0, (time.perf_counter() - t0) * 1e3, 0)
            t_dec0 = time.perf_counter()
            token_ids = self.model.greedy_decode(
                self._prompt_ids,
                cross_kv,
                max_new_tokens=max_new_tokens,
                cancel_event=cancel_event,
            )
            dec_ms = (time.perf_counter() - t_dec0) * 1e3
            mx.synchronize()
            del cross_kv, input_features
            if token_ids is None:
                return RefinerResult("cancelled", "", enc_ms, dec_ms, (time.perf_counter() - t0) * 1e3, 0)
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
            n_gen = max(0, len(token_ids) - len(self._prompt_ids))
            total_ms = (time.perf_counter() - t0) * 1e3
            return RefinerResult("ok" if text else "empty", text, enc_ms, dec_ms, total_ms, n_gen)
        except Exception as exc:
            with suppress(Exception):
                mx.synchronize()
            return RefinerResult(
                "error",
                "",
                0.0,
                0.0,
                (time.perf_counter() - t0) * 1e3,
                0,
                error=f"{type(exc).__name__}: {exc}",
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.model = None
        self.feature_extractor = None
        self.tokenizer = None
        self._mx.clear_cache()
