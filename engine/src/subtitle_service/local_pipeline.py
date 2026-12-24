import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
import ctypes
from dataclasses import dataclass, replace
import hashlib
import inspect
from itertools import count
import logging
from pathlib import Path
import re
import threading
import time
from typing import NamedTuple

import numpy as np

from .backend import BackendError, Caption, CaptionDelta, CaptionDiscard, validate_zh_caption
from .right_context import (
    FRAME_SAMPLES,
    MAX_RIGHT_SAMPLES,
    choose_right,
    last_alnum_char,
    strip_cross_boundary_dup_char,
)
from .speaker_tracker import (
    SpeakerIdentityTracker,
    WeSpeakerCoreMlBridge,
    format_mt_source_ja,
)
from .cohere_asr.refiner import (
    REQUIRED_SNAPSHOT_FILES as COHERE_REQUIRED_FILES,
    RefinerWindow,
    RefinerWindowAccumulator,
)
from .mt_cache_contract import (
    canonical_messages,
    canonical_prompt_ids,
    compute_cache_plan,
    reconcile_cache_ledger,
    token_ids_sha256,
)

log = logging.getLogger(__name__)
RATE = 16000
_KANA = re.compile(r"[\u3041-\u309f\u30a1-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
_REPEAT = re.compile(r"(.{2,16}?)\1{3,}")
_PUNCT_STRIP = re.compile(r"[\s\u3000、。．，？！?!「」『』（）()]+")
_NON_SPEECH_STRIP = re.compile(r"[\s\u3000、。．，？！?!「」『』（）()・…〜～ー\-—.,:;\"'‘’“”]+")


def _has_meaningful_ja(text: str) -> bool:
    return bool(text and _NON_SPEECH_STRIP.sub("", text))


BGM_GATE_MIN_AUDIO_S = 1.5
BGM_GATE_MAX_CPS = 4.5
BGM_GATE_MIN_MAX_PROB = 0.45
BGM_GATE_MIN_SPEECH_FRAMES = 2
BGM_GATE_FRAME_PROB = 0.50


class SileroSpeechGate:
    """Thread-local / single-worker unpadded Silero ONNX scorer to reject sparse BGM hallucinations."""

    _WIN = 512

    def __init__(self, vad_path: Path):
        vad_file = Path(vad_path)
        if not vad_file.is_file():
            raise FileNotFoundError(f"Silero VAD ONNX missing: {vad_file}")
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self._sess = ort.InferenceSession(str(vad_file), sess_options=so, providers=["CPUExecutionProvider"])
        in_names = {inp.name for inp in self._sess.get_inputs()}
        if not {"x", "h", "c"}.issubset(in_names):
            raise ValueError(f"Incompatible Silero ONNX inputs {sorted(in_names)}; expected x, h, c")

    def speech_stats(self, samples: np.ndarray) -> tuple[float, int, int]:
        """Return (max_prob, frames_ge_0.50, n_frames) on unpadded 16kHz mono float32 PCM."""
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return 0.0, 0, 0
        win = self._WIN
        n_frames = (audio.size + win - 1) // win
        if audio.size % win == 0:
            frames = audio.reshape(n_frames, win)
        else:
            padded = np.zeros(n_frames * win, dtype=np.float32)
            padded[: audio.size] = audio
            frames = padded.reshape(n_frames, win)
        h = np.zeros((2, 1, 64), dtype=np.float32)
        c = np.zeros((2, 1, 64), dtype=np.float32)
        max_prob = 0.0
        speech_frames = 0
        for i in range(n_frames):
            out, h, c = self._sess.run(None, {"x": frames[i : i + 1], "h": h, "c": c})
            prob = float(out[0, 0])
            if prob > max_prob:
                max_prob = prob
            if prob >= BGM_GATE_FRAME_PROB:
                speech_frames += 1
        return max_prob, speech_frames, n_frames

    def has_speech(
        self,
        samples: np.ndarray,
        *,
        min_max_prob: float = BGM_GATE_MIN_MAX_PROB,
        min_speech_frames: int = BGM_GATE_MIN_SPEECH_FRAMES,
    ) -> bool:
        max_prob, speech_frames, _ = self.speech_stats(samples)
        return max_prob >= min_max_prob and speech_frames >= min_speech_frames


def _slice_owned_pcm(
    samples: np.ndarray,
    *,
    start_sample: int = 0,
    dedup_before_sample: int = 0,
) -> np.ndarray:
    audio = np.ascontiguousarray(samples, dtype=np.float32)
    if dedup_before_sample > start_sample:
        owned_off = min(len(audio), max(0, int(dedup_before_sample - start_sample)))
        return audio[owned_off:]
    return audio


def filter_bgm_hallucination(
    text: str,
    samples: np.ndarray,
    *,
    speech_gate: SileroSpeechGate | None,
    min_audio_s: float = BGM_GATE_MIN_AUDIO_S,
    max_cps: float = BGM_GATE_MAX_CPS,
    min_max_prob: float = BGM_GATE_MIN_MAX_PROB,
    min_speech_frames: int = BGM_GATE_MIN_SPEECH_FRAMES,
) -> tuple[str, str | None]:
    """Suppress sparse hallucinations on >=1.5s non-speech/BGM segments without dropping real dialogue."""
    if not text or speech_gate is None:
        return text, None
    dur_s = len(samples) / float(RATE)
    if dur_s < min_audio_s:
        return text, None
    n_chars = len(_NON_SPEECH_STRIP.sub("", text))
    if n_chars == 0 or (n_chars / dur_s) >= max_cps:
        return text, None
    if not speech_gate.has_speech(
        samples,
        min_max_prob=min_max_prob,
        min_speech_frames=min_speech_frames,
    ):
        return "", "bgm_low_speech_prob"
    return text, None
VAD_SHA = "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"
MODEL_FILES = (
    "encoder-epoch-99-avg-1.int8.onnx", "decoder-epoch-99-avg-1.onnx",
    "joiner-epoch-99-avg-1.int8.onnx", "tokens.txt",
)


class _Cancelled(Exception):
    pass


def _collapse_repetition(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = _REPEAT.sub(r"\1", text)
    return text.strip()


def _dedup_boundary_ja(prev_ja: str, curr_ja: str) -> str:
    """Trim duplicated leading phrase in curr_ja that matches suffix of prev_ja."""
    if not prev_ja or not curr_ja:
        return curr_ja
    prev_norm = _PUNCT_STRIP.sub("", prev_ja)
    if len(prev_norm) < 2:
        return curr_ja
    # Map normalized indices of curr_ja back to raw string indices
    norm_chars: list[str] = []
    raw_end_for_norm_len: list[int] = [0]
    for idx, ch in enumerate(curr_ja):
        if not _PUNCT_STRIP.match(ch):
            norm_chars.append(ch)
            raw_end_for_norm_len.append(idx + 1)
    curr_norm = "".join(norm_chars)
    max_k = min(12, len(prev_norm), len(curr_norm))
    for k in range(max_k, 1, -1):
        if prev_norm.endswith(curr_norm[:k]):
            trimmed = curr_ja[raw_end_for_norm_len[k]:].lstrip("、。．，？！?! \u3000")
            return trimmed if trimmed else curr_ja
    return curr_ja


def _call_with_cancel(fn, *args, cancel_event: threading.Event | None, **kwargs):
    sig = inspect.signature(fn).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())
    extra = {k: v for k, v in kwargs.items() if has_var_kw or k in sig}
    if cancel_event is not None and (has_var_kw or "cancel_event" in sig):
        extra["cancel_event"] = cancel_event
    return fn(*args, **extra)


_SPEAKER_TAG_RE = re.compile(r"\[S\d+\]\s*")
_SPEAKER_TAG_TAIL_RE = re.compile(r"\[(?:S\d*)?$")
_GLOSSARY_HINT_RE = re.compile(r"[（(]术语[：:][^）)]*[）)]")
_GLOSSARY_TAIL_RE = re.compile(r"[（(]术语(?:[：:][^）)]*)?$")
_GLOSSARY_STREAM_TAIL_RE = re.compile(r"[（(](?:术(?:语(?:[：:][^）)]*)?)?)?$")


@dataclass(frozen=True)
class RecognizedSegment:
    segment_id: int
    start_sample: int
    end_sample: int
    text_ja: str
    speaker: str | None = None


@dataclass(frozen=True)
class _EmittedChunk:
    start_sample: int
    samples: np.ndarray
    dedup_before_sample: int = 0
    cut_reason: str = "vad_natural"
    right_pcm: np.ndarray | None = None
    consumed_sample: int = 0


class _FutureAudioAccess(Exception):
    """Raised when prospective cut search attempts to read unseen samples."""


class _ObservedPrefix:
    """Read-only view with nominal prospective length and no unseen PCM backing."""

    def __init__(self, prefix: np.ndarray, nominal_length: int):
        self.prefix = prefix
        self.nominal_length = nominal_length

    def __len__(self) -> int:
        return self.nominal_length

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.nominal_length)
            indices = range(start, stop, step)
            if indices and max(indices[0], indices[-1]) >= len(self.prefix):
                raise _FutureAudioAccess()
            return self.prefix[start:stop] if step == 1 else self.prefix[list(indices)]
        if isinstance(key, int):
            index = key + self.nominal_length if key < 0 else key
            if not 0 <= index < self.nominal_length:
                raise IndexError(index)
            if index >= len(self.prefix):
                raise _FutureAudioAccess()
            return self.prefix[index]
        raise _FutureAudioAccess()


@dataclass(frozen=True)
class _SpeculativeAsrResult:
    start_sample: int
    end_sample: int
    dedup_before_sample: int
    samples: np.ndarray
    prev_last_tok_sample: int
    prev_ja: str
    text: str
    decode_meta: dict
    timed_tokens: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _DraftSnapshot:
    start_sample: int
    end_sample: int
    samples: np.ndarray
    dedup_before_sample: int = 0


class _DraftHypothesis(NamedTuple):
    start_sample: int
    end_sample: int
    text_ja: str
    owned_boundary: int | None


_DRAFT_CLAUSE_END = (
    "。", "？", "！", "?", "!", "、",
    "けど", "けれど", "から", "ので", "よね", "ですね",
    "ます", "です", "した", "ない", "たい", "って",
    "かな", "だね", "だよ", "でしょ", "じゃん", "もん", "ね", "よ",
)


def _should_emit_draft_ja(prev_ja: str, curr_ja: str) -> bool:
    if not curr_ja or curr_ja == prev_ja:
        return False
    curr_norm = _NON_SPEECH_STRIP.sub("", curr_ja)
    if len(curr_norm) < 8:
        return False
    prev_norm = _NON_SPEECH_STRIP.sub("", prev_ja) if prev_ja else ""
    if prev_norm:
        if len(curr_norm) < len(prev_norm) + 5:
            return False
        if not (
            curr_norm.startswith(prev_norm[: min(4, len(prev_norm))])
            or curr_ja.endswith(("。", "？", "！", "?", "!"))
        ):
            return False
    return len(curr_norm) >= 16 or curr_ja.endswith(_DRAFT_CLAUSE_END)


@dataclass(frozen=True)
class _PendingAudio:
    segment_id: int
    start_sample: int
    end_sample: int
    samples: np.ndarray
    has_overlap: bool = False
    dedup_before_sample: int = 0
    best_draft_ja: str = ""
    best_draft_end_sample: int = 0
    cut_reason: str = "vad_natural"
    verify_owned_speech: bool = False
    right_pcm: np.ndarray | None = None
    consumed_sample: int = 0


def _guard_final_against_draft(
    final_ja: str,
    item: _PendingAudio,
    *,
    retry_beam_fn=None,
) -> tuple[str, str]:
    """Prevent collapsed Final ASR from discarding a substantially longer Draft preview."""
    draft_ja = item.best_draft_ja
    if not draft_ja:
        return final_ja, "none"
    draft_norm = _NON_SPEECH_STRIP.sub("", draft_ja)
    final_norm = _NON_SPEECH_STRIP.sub("", final_ja)
    threshold = max(4, int(len(draft_norm) * 0.55))
    if len(draft_norm) < 6 or len(final_norm) >= threshold:
        return final_ja, "none"
    if retry_beam_fn is not None:
        beam_ja = retry_beam_fn() or ""
        beam_norm = _NON_SPEECH_STRIP.sub("", beam_ja)
        if len(beam_norm) > len(final_norm):
            final_ja, final_norm = beam_ja, beam_norm
        if len(final_norm) >= threshold:
            return final_ja, "beam_recovered"
    if not final_norm:
        return draft_ja, "fallback_draft"
    if (
        item.best_draft_end_sample > 0
        and (item.end_sample - item.best_draft_end_sample) >= int(0.4 * RATE)
        and draft_norm[-3:] not in final_norm
        and final_norm not in draft_norm
    ):
        return f"{draft_ja} {final_ja}".strip(), "merged_draft_tail"
    return draft_ja, "fallback_draft"


def silero_config(vad_path, pause_ms):
    import sherpa_onnx

    config = sherpa_onnx.VadModelConfig()
    config.sample_rate = RATE
    config.silero_vad.model = str(vad_path)
    config.silero_vad.threshold = .5
    config.silero_vad.min_speech_duration = .15
    config.silero_vad.min_silence_duration = pause_ms / 1000
    config.silero_vad.max_speech_duration = 4
    return config


def vad_segments(vad, frame):
    if frame is None:
        vad.flush()
    else:
        vad.accept_waveform(np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768)
    while not vad.empty():
        segment = vad.front
        start, samples = segment.start, segment.samples
        vad.pop()
        yield start, samples


class _SmartSegmenter:
    """Silero VAD wrapper with absolute-sample ring buffer, zero-loss splitting, and left overlap."""

    def __init__(
        self,
        vad,
        *,
        max_segment_s: float = 0.0,
        overlap_ms: int = 350,
        vad_preroll_ms: int = 200,
        vad_postroll_ms: int = 100,
    ):
        self.vad = vad
        self.max_segment_samples = int(round(max_segment_s * RATE)) if max_segment_s > 0 else 0
        self.overlap_samples = int(round(overlap_ms * RATE / 1000.0))
        self.preroll_samples = int(round(max(0, vad_preroll_ms) * RATE / 1000.0))
        self.postroll_samples = int(round(max(0, vad_postroll_ms) * RATE / 1000.0))
        self.total_samples = 0
        self._pcm_chunks: deque[np.ndarray] = deque()
        self._buf_origin = 0
        self._speech_origin: int | None = None
        self._burst_cut_sample = 0
        self._last_emitted_end = 0
        self._last_draft_end = 0

    def _slice_pcm(self, start: int, end: int) -> np.ndarray:
        lo = max(start, self._buf_origin)
        hi = min(end, self.total_samples)
        if lo >= hi:
            return np.empty(0, dtype=np.float32)
        parts: list[np.ndarray] = []
        pos = self._buf_origin
        for chunk in self._pcm_chunks:
            chunk_end = pos + len(chunk)
            if chunk_end > lo and pos < hi:
                s = max(0, lo - pos)
                e = min(len(chunk), hi - pos)
                parts.append(chunk[s:e])
            pos = chunk_end
            if pos >= hi:
                break
        if not parts:
            return np.empty(0, dtype=np.float32)
        return parts[0].copy() if len(parts) == 1 else np.concatenate(parts)

    def _trim_ring(self, keep_from: int) -> None:
        while self._pcm_chunks and self._buf_origin + len(self._pcm_chunks[0]) <= keep_from:
            dropped = self._pcm_chunks.popleft()
            self._buf_origin += len(dropped)

    def _find_energy_valley_cut(self, arr: np.ndarray) -> int:
        n = len(arr)
        if n <= 1:
            return n
        search_end = max(1, n - min(int(0.08 * RATE), n // 4))
        min_keep = min(int(2.0 * RATE), max(1, search_end // 2))
        search_start = min(max(min_keep, n - int(0.65 * RATE)), max(0, search_end - 1))
        win = min(int(0.16 * RATE), max(1, search_end - search_start))
        step = max(1, min(int(0.02 * RATE), win))
        if search_end - search_start <= win:
            return search_end
        best_pos = search_end - win // 2
        best_energy = float("inf")
        for s in range(search_start, search_end - win + 1, step):
            chunk = arr[s : s + win]
            energy = float(np.mean(chunk * chunk))
            if energy < best_energy:
                best_energy = energy
                best_pos = s + win // 2
        return min(n, max(1, best_pos))

    def push(self, frame: bytes | None) -> list[_EmittedChunk]:
        if self.max_segment_samples <= 0:
            return [
                _EmittedChunk(int(start), np.asarray(samples, dtype=np.float32), 0, "vad_natural")
                for start, samples in vad_segments(self.vad, frame)
            ]

        out: list[_EmittedChunk] = []
        if frame is None:
            samples_f32 = np.empty(0, dtype=np.float32)
            self.vad.flush()
        else:
            samples_f32 = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
            self._pcm_chunks.append(samples_f32)
            self.total_samples += len(samples_f32)
            self.vad.accept_waveform(samples_f32)

        while not self.vad.empty():
            segment = self.vad.front
            seg_start = int(segment.start)
            seg_samples = np.asarray(segment.samples, dtype=np.float32)
            self.vad.pop()
            seg_end = seg_start + len(seg_samples)
            emitted_end = seg_end
            if self._burst_cut_sample > seg_start:
                if seg_end > self._burst_cut_sample:
                    tail_start = max(self._buf_origin, seg_start, self._burst_cut_sample - self.overlap_samples)
                    tail_end = min(self.total_samples, seg_end + self.postroll_samples)
                    if tail_end > seg_end:
                        tail_pcm = self._slice_pcm(tail_start, tail_end)
                        if len(tail_pcm) == 0:
                            tail_start = max(seg_start, self._burst_cut_sample - self.overlap_samples)
                            tail_pcm = seg_samples[max(0, tail_start - seg_start) :]
                    else:
                        tail_start = max(seg_start, self._burst_cut_sample - self.overlap_samples)
                        tail_pcm = seg_samples[max(0, tail_start - seg_start) :]
                    if len(tail_pcm) > 0:
                        out.append(
                            _EmittedChunk(
                                tail_start,
                                tail_pcm,
                                dedup_before_sample=self._burst_cut_sample,
                                cut_reason="vad_tail",
                            )
                        )
                        emitted_end = max(emitted_end, tail_start + len(tail_pcm))
            elif seg_end > seg_start:
                emit_start = max(self._buf_origin, self._last_emitted_end, seg_start - self.preroll_samples)
                emit_end = min(self.total_samples, seg_end + self.postroll_samples)
                if emit_start == seg_start and emit_end == seg_end:
                    seg_pcm = seg_samples
                elif emit_end > emit_start:
                    seg_pcm = self._slice_pcm(emit_start, emit_end)
                    if len(seg_pcm) == 0:
                        emit_start = seg_start
                        seg_pcm = seg_samples
                else:
                    seg_pcm = np.empty(0, dtype=np.float32)
                if len(seg_pcm) > 0:
                    out.append(_EmittedChunk(emit_start, seg_pcm, 0, "vad_natural"))
                    emitted_end = max(emitted_end, emit_start + len(seg_pcm))
            self._last_emitted_end = max(self._last_emitted_end, emitted_end)
            self._burst_cut_sample = 0
            self._speech_origin = None
            self._last_draft_end = 0

        if frame is not None:
            if self.vad.is_speech_detected():
                frame_start = self.total_samples - len(samples_f32)
                if self._speech_origin is None:
                    # Backtrack up to 500ms before onset confirmation frame so delayed VAD never clips speech start.
                    self._speech_origin = max(
                        self._buf_origin,
                        self._last_emitted_end,
                        frame_start - int(0.5 * RATE),
                    )
                active_start = self._burst_cut_sample if self._burst_cut_sample > 0 else self._speech_origin
                while self.total_samples - active_start >= self.max_segment_samples:
                    arr = self._slice_pcm(active_start, self.total_samples)
                    cut_idx = self._find_energy_valley_cut(arr)
                    global_cut = active_start + cut_idx
                    if cut_idx <= 0 or global_cut <= active_start:
                        break
                    has_overlap = self._burst_cut_sample > 0
                    emit_start = max(self._buf_origin, active_start - self.overlap_samples) if has_overlap else active_start
                    seg_pcm = self._slice_pcm(emit_start, global_cut)
                    dedup_before = self._burst_cut_sample if has_overlap else 0
                    right_pcm = (
                        self._slice_pcm(global_cut, min(self.total_samples, global_cut + MAX_RIGHT_SAMPLES))
                        if has_overlap
                        else None
                    )
                    out.append(
                        _EmittedChunk(
                            emit_start,
                            seg_pcm,
                            dedup_before,
                            "energy_valley",
                            right_pcm,
                            self.total_samples,
                        )
                    )
                    self._burst_cut_sample = global_cut
                    self._last_emitted_end = max(self._last_emitted_end, global_cut)
                    self._last_draft_end = 0
                    active_start = global_cut
                    self._trim_ring(max(0, self._burst_cut_sample - self.overlap_samples))
            else:
                self._speech_origin = None
                self._burst_cut_sample = 0
                self._last_draft_end = 0
                keep_floor = max(
                    self._last_emitted_end - self.preroll_samples,
                    self.total_samples - int(1.5 * RATE),
                )
                self._trim_ring(max(0, keep_floor))
        else:
            self._speech_origin = None
            self._burst_cut_sample = 0
            self._last_draft_end = 0
            self._pcm_chunks.clear()
            self._buf_origin = self.total_samples

        return out

    def peek_prospective_valley_cut(self, next_frame_samples: int = 1024) -> _EmittedChunk | None:
        """Read-only prediction of an imminent energy_valley cut using only arrived PCM."""
        if (
            self.max_segment_samples <= 0
            or next_frame_samples <= 0
            or self._speech_origin is None
            or not self.vad.is_speech_detected()
        ):
            return None
        owner = self._burst_cut_sample
        active_start = owner if owner > 0 else self._speech_origin
        available = self.total_samples - active_start
        nominal = available + next_frame_samples
        if not (available < self.max_segment_samples <= nominal):
            return None
        past = self._slice_pcm(active_start, self.total_samples)
        if len(past) != available:
            return None
        try:
            cut_idx = self._find_energy_valley_cut(_ObservedPrefix(past, nominal))
        except _FutureAudioAccess:
            return None
        global_cut = active_start + cut_idx
        has_overlap = owner > 0
        emit_start = max(self._buf_origin, active_start - self.overlap_samples) if has_overlap else active_start
        if cut_idx <= 0 or not (emit_start < global_cut <= self.total_samples):
            return None
        seg_pcm = self._slice_pcm(emit_start, global_cut)
        if len(seg_pcm) != global_cut - emit_start:
            return None
        return _EmittedChunk(emit_start, seg_pcm, owner if has_overlap else 0, "energy_valley")

    def active_preview_snapshot(self, *, min_speech_s: float = 1.5, min_step_s: float = 1.2) -> _DraftSnapshot | None:
        if self.max_segment_samples <= 0 or self._speech_origin is None or not self.vad.is_speech_detected():
            return None
        active_start = self._burst_cut_sample if self._burst_cut_sample > 0 else self._speech_origin
        if self.total_samples - active_start < int(min_speech_s * RATE):
            return None
        if self.total_samples - max(active_start, self._last_draft_end) < int(min_step_s * RATE):
            return None
        has_overlap = self._burst_cut_sample > 0
        emit_start = max(self._buf_origin, active_start - self.overlap_samples) if has_overlap else active_start
        seg_pcm = self._slice_pcm(emit_start, self.total_samples)
        if len(seg_pcm) == 0:
            return None
        dedup_before = self._burst_cut_sample if has_overlap else 0
        self._last_draft_end = self.total_samples
        return _DraftSnapshot(emit_start, self.total_samples, seg_pcm, dedup_before)

    def push_and_preview(self, frame: bytes | None, *, draft_interval_s: float = 0.0) -> tuple[list[_EmittedChunk], _DraftSnapshot | None]:
        released = self.push(frame)
        if released or frame is None or draft_interval_s <= 0:
            return released, None
        snap = self.active_preview_snapshot(
            min_speech_s=max(1.6, draft_interval_s),
            min_step_s=draft_interval_s,
        )
        return released, snap


class ReazonRecognizer:
    def __init__(self, snapshot, vad_path, config):
        import sherpa_onnx

        self.sherpa = sherpa_onnx
        self.model = sherpa_onnx.OfflineRecognizer.from_transducer(
            **{key: str(snapshot / filename) for key, filename in zip(
                ("encoder", "decoder", "joiner", "tokens"), MODEL_FILES, strict=True)},
            num_threads=config.threads, sample_rate=RATE, provider="cpu",
        )
        self.vad_config = silero_config(vad_path, config.vad_pause_ms)
        self.decode(np.zeros(RATE, dtype=np.float32))
        self.new_vad()

    def new_vad(self):
        return self.sherpa.VoiceActivityDetector(self.vad_config, buffer_size_in_seconds=120)

    def decode(self, samples):
        stream = self.model.create_stream()
        stream.accept_waveform(RATE, samples)
        self.model.decode_stream(stream)
        return stream.result.text.strip()

    def segments(self, vad, frame, segment_ids, record):
        out = []
        for start, samples in vad_segments(vad, frame):
            segment_id = next(segment_ids)
            end = start + len(samples)
            if record:
                span = {"segment_id": segment_id, "start_sample": start, "end_sample": end}
                record("vad_released", **span)
                record("asr_start", **span)
            text = self.decode(samples)
            meaningful = _has_meaningful_ja(text)
            if record:
                extra = {"mt_skipped": "punct_only"} if (text and not meaningful) else {}
                record("asr_end", text_ja=text, **span, **extra)
            if meaningful:
                out.append(RecognizedSegment(segment_id, start, end, text))
        return out


class Qwen3AsrRecognizer:
    def __init__(self, snapshot, vad_path, config):
        import mlx.core as mx
        import sherpa_onnx
        from mlx_audio.lm.generate import generate_step
        from mlx_audio.lm.sample_utils import make_logits_processors
        from mlx_audio.stt import load

        self.sherpa = sherpa_onnx
        self.vad_config = silero_config(vad_path, config.vad_pause_ms)
        self._mx = mx
        self._generate_step = generate_step
        loaded = load(str(snapshot))
        self.model = getattr(loaded, "_model", loaded)
        mx.set_cache_limit(1024 * 1024 * 1024)

        prefix_str = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        suffix_str = "<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage Japanese<asr_text>"
        self._prefix_ids = mx.array(self.model._tokenizer.encode(prefix_str, return_tensors="np")[0], dtype=mx.int32)
        self._suffix_ids = mx.array(self.model._tokenizer.encode(suffix_str, return_tensors="np")[0], dtype=mx.int32)
        self._prefix_emb = self.model.model.embed_tokens(self._prefix_ids[None, :])[0]
        self._suffix_emb = self.model.model.embed_tokens(self._suffix_ids[None, :])[0]
        self._audio_token_id = int(self.model.config.audio_token_id)
        self._eos_ids = self.model._eos_token_ids()
        self._sampler = lambda logits: mx.argmax(logits, axis=-1)
        self._logits_processors = make_logits_processors(repetition_penalty=1.15, repetition_context_size=64)
        mx.eval(self._prefix_ids, self._suffix_ids, self._prefix_emb, self._suffix_emb)
        self.decode(np.zeros(RATE // 2, dtype=np.float32))

    def new_vad(self):
        return self.sherpa.VoiceActivityDetector(self.vad_config, buffer_size_in_seconds=120)

    def _encode_audio_clean(self, input_features):
        import mlx.nn as nn

        mx = self._mx
        enc = self.model.audio_tower
        t_len = int(input_features.shape[-1])
        chunk_size = enc.n_window * 2
        num_chunks = (t_len + chunk_size - 1) // chunk_size
        chunk_lengths = []
        chunks = []
        feat = input_features[0]
        pos = 0
        for j in range(num_chunks):
            clen = chunk_size if (j < num_chunks - 1 or t_len % chunk_size == 0) else (t_len % chunk_size)
            chunk_lengths.append(clen)
            c = feat[:, pos : pos + clen]
            if clen < chunk_size and num_chunks > 1:
                c = mx.pad(c, [(0, 0), (0, chunk_size - clen)])
            chunks.append(c)
            pos += clen
        padded_feature = mx.stack(chunks, axis=0)
        x = padded_feature[:, :, :, None]
        x = nn.gelu(enc.conv2d1(x))
        x = nn.gelu(enc.conv2d2(x))
        x = nn.gelu(enc.conv2d3(x))
        b, f, t, c = x.shape
        x = x.transpose(0, 2, 3, 1).reshape(b, t, c * f)
        x = enc.conv_out(x)
        x = x + enc.positional_embedding(x.shape[1])[None, :, :]
        if num_chunks == 1:
            hidden_states = x[0]
        else:
            last_len = chunk_lengths[-1]
            rem = last_len % 100
            fl = ((rem - 1) // 2) + 1
            last_cnn_len = ((((fl - 1) // 2) + 1 - 1) // 2) + 1 + (last_len // 100) * 13
            parts = [x[i] for i in range(num_chunks - 1)] + [x[-1, :last_cnn_len]]
            hidden_states = mx.concatenate(parts, axis=0)

        max_len_after_cnn = int(x.shape[1])
        window_aftercnn = max_len_after_cnn * (enc.n_window_infer // (enc.n_window * 2))
        total_cnn_len = int(hidden_states.shape[0])
        cu_seqlens = [0]
        cur = 0
        while cur < total_cnn_len:
            step = min(window_aftercnn, total_cnn_len - cur)
            cur += step
            cu_seqlens.append(cur)
        attention_mask = enc._create_block_attention_mask(
            total_cnn_len, cu_seqlens, hidden_states.dtype
        )[None, None, :, :]
        hidden_states = hidden_states[None, :, :]
        for layer in enc.layers:
            hidden_states = layer(hidden_states, mask=attention_mask)
        hidden_states = enc.ln_post(hidden_states[0])
        hidden_states = nn.gelu(enc.proj1(hidden_states))
        return enc.proj2(hidden_states)

    def decode(self, samples, *, cancel_event: threading.Event | None = None):
        if cancel_event is not None and cancel_event.is_set():
            return ""
        mx = self._mx
        audio = np.asarray(samples, dtype=np.float32)
        max_tokens = min(256, max(48, int(len(audio) / RATE * 18)))
        input_features, _, _ = self.model._preprocess_audio(audio)
        audio_features = self._encode_audio_clean(input_features).astype(self._prefix_emb.dtype)
        input_embeddings = mx.concatenate([self._prefix_emb, audio_features, self._suffix_emb], axis=0)
        audio_pads = mx.full((audio_features.shape[0],), self._audio_token_id, dtype=mx.int32)
        prompt = mx.concatenate([self._prefix_ids, audio_pads, self._suffix_ids], axis=0)

        def _check_cancel(_processed, _total):
            if cancel_event is not None and cancel_event.is_set():
                raise _Cancelled()

        tokens: list[int] = []
        try:
            for token, _ in self._generate_step(
                prompt=prompt,
                input_embeddings=input_embeddings,
                model=self.model,
                max_tokens=max_tokens,
                sampler=self._sampler,
                logits_processors=self._logits_processors,
                prefill_step_size=512,
                prompt_progress_callback=_check_cancel if cancel_event is not None else None,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    return ""
                tid = int(token)
                if tid in self._eos_ids:
                    break
                tokens.append(tid)
        except _Cancelled:
            return ""
        raw = self.model._tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return _collapse_repetition(raw)


WATERMARK_GUARD_SAMPLES = int(0.08 * RATE)
WATERMARK_FALLBACK_SLACK_SAMPLES = int(0.24 * RATE)


def _effective_dedup_sample(
    *,
    start_sample: int,
    dedup_before_sample: int,
    prev_last_tok_sample: int | None = None,
) -> int:
    if dedup_before_sample <= 0:
        return 0
    if prev_last_tok_sample is None:
        return dedup_before_sample
    if prev_last_tok_sample > 0:
        return min(dedup_before_sample, prev_last_tok_sample + WATERMARK_GUARD_SAMPLES)
    return max(start_sample, dedup_before_sample - WATERMARK_FALLBACK_SLACK_SAMPLES)


def _filter_tokens_by_sample_with_watermark(
    tokens: list[tuple[float, float, str]],
    *,
    start_sample: int,
    dedup_before_sample: int,
    pad_s: float,
    end_before_sample: int | None = None,
) -> tuple[str, int]:
    """Keep tokens whose midpoint >= dedup_before_sample and return (text, last_token_end_sample)."""
    if not tokens:
        return "", 0
    timed = [
        (txt, start_sample + int(round(((st + en) * 0.5 - pad_s) * RATE)))
        for st, en, txt in tokens
    ]
    if dedup_before_sample <= 0 and end_before_sample is None:
        joined = "".join(t[0] for t in timed).strip()
        last_tok = max(0, max(t[1] for t in timed)) if _has_meaningful_ja(joined) else 0
        return joined, last_tok
    kept = [(txt, pos) for txt, pos in timed
            if pos >= dedup_before_sample and (end_before_sample is None or pos < end_before_sample)]
    if not kept:
        return "", 0
    joined = "".join(txt for txt, _ in kept).strip()
    if len(kept) < len(timed):
        joined = joined.lstrip("、。．，？！?! \u3000")
    last_tok = max(0, max(abs_mid for _, abs_mid in kept)) if _has_meaningful_ja(joined) else 0
    return joined, last_tok


def _filter_tokens_by_sample(
    tokens: list[tuple[float, float, str]],
    *,
    start_sample: int,
    dedup_before_sample: int,
    pad_s: float,
) -> str:
    """Keep tokens whose midpoint falls at or after dedup_before_sample on the absolute PCM axis."""
    text, _ = _filter_tokens_by_sample_with_watermark(
        tokens,
        start_sample=start_sample,
        dedup_before_sample=dedup_before_sample,
        pad_s=pad_s,
    )
    return text


def _is_isolated_single_char_tail(
    text: str,
    *,
    cut_reason: str,
    dedup_before_sample: int,
) -> bool:
    """Suppress isolated 1-kana residue at a trimmed vad_tail boundary (e.g. 'よ。', 'か。', 'い。')."""
    if cut_reason != "vad_tail" or dedup_before_sample <= 0 or not text:
        return False
    norm = _NON_SPEECH_STRIP.sub("", text)
    if len(norm) != 1 or not _KANA.fullmatch(norm):
        return False
    if any(ch in text for ch in ("?", "？", "!", "！")):
        return False
    return True


class _AneFallback(Exception):
    def __init__(self, code: int):
        super().__init__(f"ane_fallback:{code}")
        self.code = code


class _NemoAneToken(ctypes.Structure):
    _fields_ = [("token_id", ctypes.c_int32), ("frame", ctypes.c_int32)]


class _NemoAneTimings(ctypes.Structure):
    _fields_ = [
        ("frontend_ms", ctypes.c_double),
        ("predict_ms", ctypes.c_double),
        ("output_copy_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("bucket_mel", ctypes.c_int32),
        ("mel_frames", ctypes.c_int32),
        ("enc_frames", ctypes.c_int32),
    ]


class NeMoAneBridge:
    """ctypes binding for libnemo_ane.dylib (CoreML ANE FastConformer + Accelerate RNNT)."""

    _CANCEL_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
    _ANE_BUCKETS = ("fc_S256_w8a16.mlmodelc", "fc_M560_w8a16.mlmodelc", "fc_L1024_w8a16.mlmodelc")

    @classmethod
    def is_ready(cls, ane_dir: Path) -> bool:
        return (ane_dir / "libnemo_ane.dylib").is_file() and all((ane_dir / b).is_dir() for b in cls._ANE_BUCKETS)

    def __init__(self, ane_dir: Path, gguf_path: Path):
        lib = ctypes.CDLL(str(ane_dir / "libnemo_ane.dylib"))
        self._lib = lib
        lib.nemo_ane_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.nemo_ane_create.restype = ctypes.c_void_p
        lib.nemo_ane_destroy.argtypes = [ctypes.c_void_p]
        lib.nemo_ane_wired_mb.argtypes = []
        lib.nemo_ane_wired_mb.restype = ctypes.c_double
        lib.nemo_ane_retired.argtypes = [ctypes.c_void_p]
        lib.nemo_ane_retired.restype = ctypes.c_int
        self._has_eval_count = hasattr(lib, "nemo_ane_eval_count")
        if self._has_eval_count:
            lib.nemo_ane_eval_count.argtypes = [ctypes.c_void_p]
            lib.nemo_ane_eval_count.restype = ctypes.c_uint64
        self._has_timings = hasattr(lib, "nemo_ane_last_timings")
        if self._has_timings:
            lib.nemo_ane_last_timings.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NemoAneTimings)]
            lib.nemo_ane_last_timings.restype = ctypes.c_int
        lib.nemo_ane_transcribe.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            self._CANCEL_CB,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(_NemoAneToken),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.nemo_ane_transcribe.restype = ctypes.c_int
        lib.nemo_ane_detokenize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.nemo_ane_detokenize.restype = ctypes.c_int

        err = ctypes.create_string_buffer(512)
        handle = lib.nemo_ane_create(str(ane_dir).encode("utf-8"), str(gguf_path).encode("utf-8"), err, 512)
        if not handle:
            raise RuntimeError(f"nemo_ane_create failed: {err.value.decode('utf-8', 'replace')}")
        self._handle = handle
        self._retired_logged = False
        self.last_timings: dict | None = None
        self.last_token_end_sample: int = 0
        self.last_first_token_sample: int = 0
        self.last_timed_tokens: tuple[tuple[int, int], ...] = ()

    @property
    def retired(self) -> bool:
        return self._handle is None or bool(self._lib.nemo_ane_retired(self._handle))

    def wired_mb(self) -> float:
        return float(self._lib.nemo_ane_wired_mb())

    def eval_count(self) -> int:
        if self._handle is None or not getattr(self, "_has_eval_count", False):
            return 0
        return int(self._lib.nemo_ane_eval_count(self._handle))

    def transcribe(
        self,
        samples: np.ndarray,
        *,
        pad_samples: int,
        use_beam: bool | int,
        cancel_event: threading.Event | None = None,
        start_sample: int = 0,
        dedup_before_sample: int = 0,
        prev_last_tok_sample: int | None = None,
        prev_ja: str = "",
        end_before_sample: int | None = None,
    ) -> str:
        self.last_token_end_sample = 0
        self.last_first_token_sample = 0
        self.last_timed_tokens = ()
        if self.retired:
            raise _AneFallback(-2)
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        out_buf = ctypes.create_string_buffer(8192)
        max_toks = 1024
        toks = (_NemoAneToken * max_toks)()
        n_toks = ctypes.c_int32(0)
        cb = self._CANCEL_CB(lambda _ud: 1 if (cancel_event is not None and cancel_event.is_set()) else 0) if cancel_event is not None else self._CANCEL_CB()
        rc = self._lib.nemo_ane_transcribe(
            self._handle,
            audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(audio.size),
            int(pad_samples),
            int(use_beam),
            cb,
            None,
            out_buf,
            8192,
            toks,
            max_toks,
            ctypes.byref(n_toks),
            None,
            0,
        )
        if rc == 1 or (cancel_event is not None and cancel_event.is_set()):
            return ""
        if rc != 0:
            if rc == -2 and not self._retired_logged:
                self._retired_logged = True
                log.warning("nemo_ane retired; falling back to speech.cpp MTL0 GPU")
            raise _AneFallback(rc)
        if getattr(self, "_has_timings", False):
            t_struct = _NemoAneTimings()
            if self._lib.nemo_ane_last_timings(self._handle, ctypes.byref(t_struct)) == 0:
                self.last_timings = {
                    "frontend_ms": round(float(t_struct.frontend_ms), 2),
                    "predict_ms": round(float(t_struct.predict_ms), 2),
                    "output_copy_ms": round(float(t_struct.output_copy_ms), 2),
                    "decode_ms": round(float(t_struct.decode_ms), 2),
                    "total_ms": round(float(t_struct.total_ms), 2),
                    "bucket_mel": int(t_struct.bucket_mel),
                    "mel_frames": int(t_struct.mel_frames),
                    "enc_frames": int(t_struct.enc_frames),
                }
        text = ""
        used_timed_filter = False
        cnt = min(int(n_toks.value), max_toks)
        tok_abs = [int(toks[i].frame) * 1280 - pad_samples + start_sample for i in range(cnt)]
        self.last_timed_tokens = tuple((int(toks[i].token_id), pos) for i, pos in enumerate(tok_abs))
        effective_cut = _effective_dedup_sample(
            start_sample=start_sample,
            dedup_before_sample=dedup_before_sample,
            prev_last_tok_sample=prev_last_tok_sample,
        )
        kept_abs: list[int] = []
        if (effective_cut > 0 and cnt > 0) or end_before_sample is not None:
            used_timed_filter = True
            kept_pairs = [
                (int(toks[i].token_id), tok_abs[i])
                for i in range(cnt)
                if tok_abs[i] >= effective_cut and (end_before_sample is None or tok_abs[i] < end_before_sample)
            ]
            if not kept_pairs:
                self.last_token_end_sample = 0
                return ""
            kept_ids = [p[0] for p in kept_pairs]
            kept_abs = [p[1] for p in kept_pairs]
            arr = (ctypes.c_int32 * len(kept_ids))(*kept_ids)
            detok_buf = ctypes.create_string_buffer(8192)
            if self._lib.nemo_ane_detokenize(self._handle, arr, len(kept_ids), detok_buf, 8192) == 0:
                text = detok_buf.value.decode("utf-8", "replace").strip()
                if len(kept_ids) < cnt:
                    text = text.lstrip("、。．，？！?! \u3000")
        else:
            text = out_buf.value.decode("utf-8", "replace").strip()
            kept_abs = tok_abs
        dedup_trimmed = False
        if dedup_before_sample > 0 and prev_ja and text:
            deduped = _dedup_boundary_ja(prev_ja, text)
            dedup_trimmed = deduped != text
            text = deduped
        if text in ("ピッ!", "ピッ", "ピッ。"):
            self.last_token_end_sample = 0
            self.last_first_token_sample = 0
            return ""
        text = _collapse_repetition(text)
        has_meaningful = bool(kept_abs and _has_meaningful_ja(text))
        # Fail closed when _dedup_boundary_ja trims leading chars because kept_abs
        # still starts at the removed prefix token rather than the remaining head.
        self.last_first_token_sample = (
            max(0, min(kept_abs)) if (has_meaningful and not dedup_trimmed) else 0
        )
        self.last_token_end_sample = max(0, max(kept_abs)) if has_meaningful else 0
        return text

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.nemo_ane_destroy(self._handle)
            self._handle = None


class SpeechCppNeMoRecognizer:
    """ctypes binding for speech.cpp FastConformer-RNNT running on CPU or staggered MTL0."""

    _PROGRESS_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_double, ctypes.c_void_p)
    _OPT_TIMESTAMPS = 8
    _OPT_DECODING = 10
    _OPT_DECODE_ON_CPU = 44
    _SPEECH_OK = 0
    _SPEECH_CANCELLED = 1

    def __init__(self, dylib_path: Path, model_path: Path, vad_path: Path, config):
        import sherpa_onnx

        self.sherpa = sherpa_onnx
        self._vad_path = Path(vad_path)
        self._speech_gate: SileroSpeechGate | None = None
        self._speech_gate_failed = False
        self._speech_gate_lock = threading.Lock()
        self.vad_config = silero_config(vad_path, config.vad_pause_ms)
        self._decoding = config.decoding.encode("utf-8")
        self._device = getattr(config, "device", "cpu")
        self._fallback_device = "gpu" if self._device == "ane" else self._device
        self._pad_samples = int(round(getattr(config, "pad_ms", 350) * RATE / 1000.0))
        self._pad_s = self._pad_samples / float(RATE)
        self._ane = None
        self._ane_init_fallback_reason: str | None = None
        self.last_decode_meta: dict = {
            "backend": "uninitialized",
            "fallback_reason": None,
            "bgm_filtered": None,
            "first_token_sample": 0,
            "last_token_end_sample": 0,
            "effective_cut_sample": 0,
            "timings": None,
        }
        if self._device == "ane":
            ane_dir = dylib_path.parent.parent / "nemo-ane"
            if NeMoAneBridge.is_ready(ane_dir):
                try:
                    self._ane = NeMoAneBridge(ane_dir, model_path)
                except Exception as exc:
                    self._ane_init_fallback_reason = "ane_init_failed"
                    log.warning("nemo_ane init failed (%s); using speech.cpp %s fallback", exc, self._fallback_device)
            else:
                self._ane_init_fallback_reason = "ane_assets_missing"
                log.warning("nemo-ane assets missing at %s; using speech.cpp %s fallback", ane_dir, self._fallback_device)

        lib = ctypes.CDLL(str(dylib_path))
        self._lib = lib
        lib.speech_log_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.speech_load_params_new.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.speech_load_params_new.restype = ctypes.c_int
        lib.speech_load_params_free.argtypes = [ctypes.c_void_p]
        lib.speech_load_params_set_device.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.speech_load_params_set_device.restype = ctypes.c_int
        lib.speech_load_params_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.speech_load_params_set_threads.restype = ctypes.c_int
        lib.speech_load_params_set_warmup.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.speech_load_params_set_warmup.restype = ctypes.c_int
        lib.speech_model_load.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.speech_model_load.restype = ctypes.c_int
        lib.speech_model_free.argtypes = [ctypes.c_void_p]
        lib.speech_request_new.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.speech_request_new.restype = ctypes.c_int
        lib.speech_request_free.argtypes = [ctypes.c_void_p]
        lib.speech_request_set_audio.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_int]
        lib.speech_request_set_audio.restype = ctypes.c_int
        lib.speech_request_set_string.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
        lib.speech_request_set_string.restype = ctypes.c_int
        lib.speech_request_set_bool.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.speech_request_set_bool.restype = ctypes.c_int
        lib.speech_request_set_progress.argtypes = [ctypes.c_void_p, self._PROGRESS_CB, ctypes.c_void_p]
        lib.speech_request_set_progress.restype = ctypes.c_int
        lib.speech_transcribe.argtypes = [ctypes.c_void_p]
        lib.speech_transcribe.restype = ctypes.c_int
        lib.speech_request_result.argtypes = [ctypes.c_void_p]
        lib.speech_request_result.restype = ctypes.c_void_p
        lib.speech_result_text.argtypes = [ctypes.c_void_p]
        lib.speech_result_text.restype = ctypes.c_char_p
        lib.speech_result_token_count.argtypes = [ctypes.c_void_p]
        lib.speech_result_token_count.restype = ctypes.c_size_t
        lib.speech_result_token.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.speech_result_token.restype = ctypes.c_int
        lib.speech_result_untimed.argtypes = [ctypes.c_void_p]
        lib.speech_result_untimed.restype = ctypes.c_char_p
        lib.speech_status_name.argtypes = [ctypes.c_int]
        lib.speech_status_name.restype = ctypes.c_char_p
        lib.speech_last_error.argtypes = []
        lib.speech_last_error.restype = ctypes.c_char_p

        lib.speech_log_set(None, None)
        self._model = None
        self._pending_model = (Path(model_path), int(config.threads))
        if not self.ane_active:
            self._load_speech_model()
        self.decode(np.zeros(RATE // 2, dtype=np.float32))

    def _load_speech_model(self):
        # Constructor, decode and close run on the same ASR executor. Runtime
        # fallback loads and warms the GPU model under the shared GPU lane.
        model_path, threads = self._pending_model
        lib = self._lib
        lparams = ctypes.c_void_p()
        if lib.speech_load_params_new(ctypes.byref(lparams)) != 0:
            raise RuntimeError("speech_load_params_new failed")
        try:
            lib.speech_load_params_set_device(lparams, self._fallback_device.encode("utf-8"))
            lib.speech_load_params_set_threads(lparams, threads)
            lib.speech_load_params_set_warmup(lparams, 1)
            model = ctypes.c_void_p()
            if lib.speech_model_load(str(model_path).encode("utf-8"), lparams, ctypes.byref(model)) != 0:
                err = lib.speech_last_error()
                raise RuntimeError(f"speech_model_load failed: {err.decode('utf-8', 'replace') if err else 'unknown'}")
            self._model = model
            self._pending_model = None
        finally:
            lib.speech_load_params_free(lparams)

    def _check_status(self, op: str, status: int) -> int:
        if status in (self._SPEECH_OK, self._SPEECH_CANCELLED):
            return status
        sname = self._lib.speech_status_name(status)
        err = self._lib.speech_last_error()
        log.warning(
            "speech_cpp_error op=%s status=%s(%d) err=%s",
            op,
            sname.decode("utf-8", "replace") if sname else "unknown",
            status,
            err.decode("utf-8", "replace") if err else "",
        )
        raise BackendError("backend_error")

    @property
    def ane_active(self) -> bool:
        return bool(getattr(self, "_ane", None) is not None and not self._ane.retired)

    def _get_speech_gate(self) -> SileroSpeechGate | None:
        gate = getattr(self, "_speech_gate", None)
        if gate is not None or getattr(self, "_speech_gate_failed", False):
            return gate
        lock = getattr(self, "_speech_gate_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._speech_gate_lock = lock
        with lock:
            gate = getattr(self, "_speech_gate", None)
            if gate is not None or getattr(self, "_speech_gate_failed", False):
                return gate
            vad_path = getattr(self, "_vad_path", None)
            if vad_path is None or not Path(vad_path).is_file():
                return None
            try:
                gate = SileroSpeechGate(Path(vad_path))
            except Exception as exc:
                self._speech_gate_failed = True
                log.warning("SileroSpeechGate init failed (%s); BGM suppression disabled", exc)
                return None
            self._speech_gate = gate
            return gate

    def new_vad(self):
        return self.sherpa.VoiceActivityDetector(self.vad_config, buffer_size_in_seconds=120)

    def decode(
        self,
        samples,
        *,
        cancel_event: threading.Event | None = None,
        start_sample: int = 0,
        dedup_before_sample: int = 0,
        prev_last_tok_sample: int | None = None,
        prev_ja: str = "",
        decoding_override: str | None = None,
        pad_ms_override: int | None = None,
        gpu_lock=None,
        end_before_sample: int | None = None,
    ):
        if (
            (self._model is None and getattr(self, "_pending_model", None) is None)
            or (cancel_event is not None and cancel_event.is_set())
        ):
            self.last_decode_meta = {
                "backend": "cancelled" if (cancel_event is not None and cancel_event.is_set()) else "uninitialized",
                "fallback_reason": None,
                "bgm_filtered": None,
                "first_token_sample": 0,
                "last_token_end_sample": 0,
                "effective_cut_sample": 0,
                "timings": None,
            }
            return ""
        pad_samples = (
            int(round(pad_ms_override * RATE / 1000.0))
            if pad_ms_override is not None
            else self._pad_samples
        )
        pad_s = pad_samples / float(RATE)
        decoding_str = decoding_override or self._decoding.decode("utf-8")
        cpp_decoding_bytes = b"beam" if decoding_str == "hybrid" else decoding_str.encode("utf-8")
        ane_mode = 0 if decoding_str == "greedy" else (2 if decoding_str == "hybrid" else 1)
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        owned_audio = _slice_owned_pcm(
            audio,
            start_sample=start_sample,
            dedup_before_sample=dedup_before_sample,
        )
        if end_before_sample is not None:
            owned_audio = owned_audio[: max(0, end_before_sample - max(start_sample, dedup_before_sample))]
        effective_cut = _effective_dedup_sample(
            start_sample=start_sample,
            dedup_before_sample=dedup_before_sample,
            prev_last_tok_sample=prev_last_tok_sample,
        )
        fallback_reason: str | None = None
        if self._device == "ane":
            ane = getattr(self, "_ane", None)
            if ane is not None and not ane.retired:
                try:
                    time_bounds = {} if end_before_sample is None else {"end_before_sample": end_before_sample}
                    text_ane = ane.transcribe(
                        audio,
                        pad_samples=pad_samples,
                        use_beam=ane_mode,
                        cancel_event=cancel_event,
                        start_sample=start_sample,
                        dedup_before_sample=dedup_before_sample,
                        prev_last_tok_sample=prev_last_tok_sample,
                        prev_ja=prev_ja,
                        **time_bounds,
                    )
                    text_ane, bgm_reason = filter_bgm_hallucination(
                        text_ane,
                        owned_audio,
                        speech_gate=self._get_speech_gate(),
                    )
                    first_tok = (
                        int(getattr(ane, "last_first_token_sample", 0) or 0)
                        if _has_meaningful_ja(text_ane)
                        else 0
                    )
                    last_tok = (
                        int(getattr(ane, "last_token_end_sample", 0) or 0)
                        if _has_meaningful_ja(text_ane)
                        else 0
                    )
                    self.last_decode_meta = {
                        "backend": "ane",
                        "decoding": decoding_str,
                        "fallback_reason": None,
                        "bgm_filtered": bgm_reason,
                        "first_token_sample": first_tok,
                        "last_token_end_sample": last_tok,
                        "effective_cut_sample": effective_cut,
                        "timings": getattr(ane, "last_timings", None),
                    }
                    return text_ane
                except _AneFallback as fb:
                    fallback_reason = (
                        "ane_too_long"
                        if fb.code == 2
                        else ("ane_retired" if fb.code == -2 else f"ane_error_{fb.code}")
                    )
            else:
                fallback_reason = (
                    "ane_retired"
                    if ane is not None
                    else (getattr(self, "_ane_init_fallback_reason", None) or "ane_unavailable")
                )
        unpadded_audio = audio
        want_timestamps = dedup_before_sample > 0 or prev_last_tok_sample is not None or end_before_sample is not None
        lock_ctx = gpu_lock if (gpu_lock is not None and self._fallback_device == "gpu") else nullcontext()
        with lock_ctx:
            if cancel_event is not None and cancel_event.is_set():
                self.last_decode_meta = {
                    "backend": "cancelled",
                    "fallback_reason": fallback_reason,
                    "bgm_filtered": None,
                    "first_token_sample": 0,
                    "last_token_end_sample": 0,
                    "effective_cut_sample": effective_cut,
                    "timings": None,
                }
                return ""
            if self._model is None:
                self._load_speech_model()
                # Native model loading has no cancellation callback. A draft
                # cancelled during warmup must never start a speech request.
                if cancel_event is not None and cancel_event.is_set():
                    self.last_decode_meta = {
                        "backend": "cancelled",
                        "fallback_reason": fallback_reason,
                        "bgm_filtered": None,
                        "first_token_sample": 0,
                        "last_token_end_sample": 0,
                        "effective_cut_sample": effective_cut,
                        "timings": None,
                    }
                    return ""
            if pad_samples > 0:
                pad = np.zeros(pad_samples, dtype=np.float32)
                audio = np.ascontiguousarray(np.concatenate([pad, audio, pad]), dtype=np.float32)
            req = ctypes.c_void_p()
            self._check_status("speech_request_new", self._lib.speech_request_new(self._model, ctypes.byref(req)))
            try:
                ptr = audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self._check_status("set_audio", self._lib.speech_request_set_audio(req, ptr, audio.size, RATE))
                self._check_status("set_decoding", self._lib.speech_request_set_string(req, self._OPT_DECODING, cpp_decoding_bytes))
                if self._fallback_device == "gpu":
                    self._check_status("set_decode_on_cpu", self._lib.speech_request_set_bool(req, self._OPT_DECODE_ON_CPU, 1))
                if want_timestamps:
                    self._check_status("set_timestamps", self._lib.speech_request_set_bool(req, self._OPT_TIMESTAMPS, 1))
                cb = None
                if cancel_event is not None:
                    cb = self._PROGRESS_CB(lambda _done, _ud: 1 if cancel_event.is_set() else 0)
                    self._check_status("set_progress", self._lib.speech_request_set_progress(req, cb, None))
                status = self._check_status("transcribe", self._lib.speech_transcribe(req))
                if status == self._SPEECH_CANCELLED or (cancel_event is not None and cancel_event.is_set()):
                    self.last_decode_meta = {
                        "backend": "cancelled",
                        "fallback_reason": fallback_reason,
                        "bgm_filtered": None,
                        "first_token_sample": 0,
                        "last_token_end_sample": 0,
                        "effective_cut_sample": effective_cut,
                        "timings": None,
                    }
                    return ""
                res = self._lib.speech_request_result(req)
                if not res:
                    raise BackendError("backend_error")
                text = ""
                used_timed_filter = False
                first_tok = 0
                last_tok = 0
                toks: list[tuple[float, float, str]] = []
                if want_timestamps and not self._lib.speech_result_untimed(res):
                    tok_count = int(self._lib.speech_result_token_count(res))
                    if tok_count > 0:
                        st = ctypes.c_double()
                        en = ctypes.c_double()
                        tp = ctypes.c_char_p()
                        for idx in range(tok_count):
                            if self._lib.speech_result_token(res, idx, ctypes.byref(st), ctypes.byref(en), ctypes.byref(tp)) == 0:
                                toks.append((float(st.value), float(en.value), tp.value.decode("utf-8", "replace") if tp.value else ""))
                if (effective_cut > 0 and toks) or end_before_sample is not None:
                    used_timed_filter = True
                    text, last_tok = _filter_tokens_by_sample_with_watermark(
                        toks,
                        start_sample=start_sample,
                        dedup_before_sample=effective_cut,
                        pad_s=pad_s,
                        end_before_sample=end_before_sample,
                    )
                    kept_abs = [
                        start_sample + int(round(((st + en) * 0.5 - pad_s) * RATE))
                        for st, en, _ in toks
                    ]
                    kept_abs = [
                        pos for pos in kept_abs
                        if pos >= effective_cut and (end_before_sample is None or pos < end_before_sample)
                    ]
                    if kept_abs and _has_meaningful_ja(text):
                        first_tok = max(0, min(kept_abs))
                else:
                    raw = self._lib.speech_result_text(res)
                    text = raw.decode("utf-8", "replace").strip() if raw else ""
                    if toks and _has_meaningful_ja(text):
                        all_abs = [
                            start_sample + int(round(((st + en) * 0.5 - pad_s) * RATE))
                            for st, en, _ in toks
                        ]
                        first_tok = max(0, min(all_abs))
                        last_tok = max(0, max(all_abs))
                dedup_trimmed = False
                if dedup_before_sample > 0 and prev_ja and text:
                    deduped = _dedup_boundary_ja(prev_ja, text)
                    dedup_trimmed = deduped != text
                    text = deduped
                if dedup_trimmed:
                    first_tok = 0
                if text in ("ピッ!", "ピッ", "ピッ。"):
                    text = ""
                else:
                    text = _collapse_repetition(text)
                gate_audio = owned_audio if (used_timed_filter or dedup_before_sample <= start_sample) else unpadded_audio
                text, bgm_reason = filter_bgm_hallucination(
                    text,
                    gate_audio,
                    speech_gate=self._get_speech_gate(),
                )
                if not _has_meaningful_ja(text):
                    first_tok = 0
                    last_tok = 0
                self.last_decode_meta = {
                    "backend": f"speech_cpp_{self._fallback_device}",
                    "decoding": decoding_str,
                    "fallback_reason": fallback_reason,
                    "bgm_filtered": bgm_reason,
                    "first_token_sample": first_tok,
                    "last_token_end_sample": last_tok,
                    "effective_cut_sample": effective_cut,
                    "timings": None,
                }
                return text
            finally:
                self._lib.speech_request_free(req)

    def close(self):
        self._pending_model = None
        if getattr(self, "_ane", None) is not None:
            self._ane.close()
            self._ane = None
        if getattr(self, "_model", None):
            self._lib.speech_model_free(self._model)
            self._model = None


class _NoopSession:
    def close(self):
        pass


class _Qwen3Session:
    def __init__(self, translator, max_turns: int):
        self._translator = translator
        self.max_turns = max_turns
        self.turns = 0
        self.last_end_sample = 0
        self.history: deque[tuple[str, str]] = deque(maxlen=max(1, max_turns))

    def close(self):
        self.turns = 0
        self.last_end_sample = 0
        self.history.clear()
        self._translator._reset_cache()


def select_effective_history(
    prior_history: list[tuple[str, str]],
    *,
    max_turns: int,
    turns_count: int | None = None,
    last_end_sample: int = 0,
    start_sample: int | None = None,
    history_extra_tokens: int = 0,
    token_budget: int = 420,
    gap_samples: int = int(12.0 * RATE),
) -> tuple[list[tuple[str, str]], str]:
    """Select active history turns identically across preview drafts and final translations."""
    if max_turns <= 0:
        return [], "disabled"
    if (
        start_sample is not None
        and last_end_sample > 0
        and (start_sample - last_end_sample) > gap_samples
    ):
        return [], "gap_reset"
    effective_turns = len(prior_history) if turns_count is None else turns_count
    if effective_turns >= max_turns or history_extra_tokens > token_budget:
        keep_n = max(1, max_turns // 2) if max_turns >= 2 else 0
        return (list(prior_history[-keep_n:]) if keep_n > 0 else []), "rolling_trim"
    return list(prior_history), "keep"


class Qwen3Translator:
    REPETITION_PENALTY = 1.08
    TURN_END_PREFIX = "<|im_end|>\n<|im_start|>user\n请翻译以下日语台词为简体中文：\n"
    EXPECTED_EOS_IDS: frozenset[int] | None = None
    SYSTEM_PROMPT = (
        "你是专业日剧与影视字幕翻译，将日语口语台词译为自然流畅的简体中文。只输出中文译文，不要解释，不要输出思考过程。\n"
        "规则：\n"
        "1. 严禁保留任何平假名或片假名；外来片假名缩写和日常物品名一律译为中文惯用词，禁止生硬音译；人名与昵称结合上下文保持一致，避免对「〜ちゃん」随意臆测性别。\n"
        "2. 严格忠实于数字、分数（如「X分のY」）、否定与疑问语气，以及受益/被动语态（「〜てもらう/〜てもらえる」表示承蒙他人帮忙或由别人来做，不可主客颠倒）。\n"
        "3. 准确保留引号内或「〜って言う/〜にする」转述的措辞原意，结合前文对话补全省略主语与场景义（如店员接待、职场、日常闲聊）。"
    )
    SPEAKER_PROMPT_RULE = (
        "4. 输入中若出现 [S01]、[S02] 等标签，仅代表不同说话人，用于结合前文推断主语与对话关系；"
        "只输出纯中文台词，严禁在译文中保留任何 [S01] 等标签。"
    )
    GLOSSARY_PROMPT_RULE = (
        "若末尾附有“（术语：…）”，仅作专名或固定译法参考，严禁在译文中输出“（术语：…）”附注。"
    )
    REPAIR_PROMPT = (
        "请将以下日语台词准确翻译为自然流畅的纯简体中文（严禁包含任何平假名或片假名；"
        "专有名词音译为中文汉字，外来词译为中文或英文；若原文为残缺句尾也请意译为自然中文短语）：\n"
    )

    CACHE_LIMIT_BYTES = 512 * 1024 * 1024

    def __init__(self, snapshot, *, context_turns: int = 2, pass_speaker: bool = False, has_glossary: bool = False):
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        mx.set_cache_limit(self.CACHE_LIMIT_BYTES)
        self._mx = mx
        self._generate = generate
        self._generate_step = __import__("mlx_lm.generate", fromlist=["generate_step"]).generate_step
        self._trim_prompt_cache = trim_prompt_cache
        self._context_turns = context_turns
        self._pass_speaker = bool(pass_speaker)
        self._has_glossary = bool(has_glossary)
        rules: list[str] = []
        if self._pass_speaker:
            rules.append(self.SPEAKER_PROMPT_RULE)
        if self._has_glossary:
            rules.append(self.GLOSSARY_PROMPT_RULE)
        if rules:
            self.SYSTEM_PROMPT = f"{type(self).SYSTEM_PROMPT}\n" + "\n".join(rules)
        self.model, self.tokenizer = load(
            str(snapshot),
            tokenizer_config={"trust_remote_code": False},
        )
        self.sampler = make_sampler(temp=0.0)
        base_vocab = int(getattr(self.tokenizer, "vocab_size", 0) or 0)
        tok_inner = getattr(self.tokenizer, "_tokenizer", None)
        vocab_n = max(base_vocab, len(tok_inner)) if tok_inner is not None else base_vocab
        self._kana_token_ids = [
            tid for tid in range(vocab_n)
            if _KANA.search(self.tokenizer.decode([tid], skip_special_tokens=False))
        ]
        self._kana_bias = None
        self.logits_processors = [
            self._make_kana_mask_processor(),
            *make_logits_processors(repetition_penalty=self.REPETITION_PENALTY, repetition_context_size=32),
        ]
        self._eos_ids = set(self.tokenizer.eos_token_ids)
        if self.EXPECTED_EOS_IDS is not None and not (self._eos_ids and self._eos_ids <= self.EXPECTED_EOS_IDS):
            raise ValueError(f"Unexpected EOS token IDs: {self._eos_ids}")

        sentinel = "<<<SPLIT_HERE>>>"
        full_template = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": f"请翻译以下日语台词为简体中文：\n{sentinel}"},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        prefix_str, self._suffix_tail = full_template.split(sentinel, 1)
        self._next_turn_prefix = self.TURN_END_PREFIX
        self._prefix_ids = self.tokenizer.encode(prefix_str, add_special_tokens=False)
        self._prefix_len = len(self._prefix_ids)
        self._prompt_cache = make_prompt_cache(self.model)
        self._cache_tokens: list[int] = list(self._prefix_ids)
        self.last_translate_meta: dict = {}
        for _ in self._generate_step(
            mx.array(self._prefix_ids, dtype=mx.int32),
            self.model,
            max_tokens=0,
            prompt_cache=self._prompt_cache,
        ):
            pass
        mx.synchronize()
        self.translate(_NoopSession(), "こんにちは")

    def _reset_cache(self):
        cache = getattr(self, "_prompt_cache", None)
        if cache:
            cur_off = int(cache[0].offset)
            if cur_off > self._prefix_len:
                self._trim_prompt_cache(cache, cur_off - self._prefix_len)
            new_off = int(cache[0].offset)
            if new_off == self._prefix_len:
                if hasattr(self, "_prefix_ids"):
                    self._cache_tokens = list(self._prefix_ids)
            elif new_off == 0:
                self._cache_tokens = []
            else:
                # Truncated below prefix_len; drop entirely so next canonical sync rebuilds from 0.
                if new_off > 0:
                    self._trim_prompt_cache(cache, new_off)
                self._cache_tokens = []

    def _canonical_history_extra_tokens(self, prior_history: list[tuple[str, str]]) -> int:
        if not prior_history:
            return 0
        with_hist = self._build_canonical_prompt_ids(prior_history, "")
        without_hist = self._build_canonical_prompt_ids([], "") if with_hist is not None else None
        if with_hist is not None and without_hist is not None:
            return max(0, len(with_hist) - len(without_hist))
        cache = getattr(self, "_prompt_cache", None)
        if cache:
            return max(0, int(cache[0].offset) - self._prefix_len)
        return 0

    def _select_effective_history(
        self,
        session,
        *,
        start_sample: int | None = None,
    ) -> tuple[list[tuple[str, str]], str]:
        if not isinstance(session, _Qwen3Session) or session.max_turns <= 0:
            return [], "disabled"
        history = getattr(session, "history", None)
        prior_history = list(history) if history is not None else []
        turns_count = len(prior_history) if prior_history else int(getattr(session, "turns", 0))
        extra_tokens = self._canonical_history_extra_tokens(prior_history)
        return select_effective_history(
            prior_history,
            max_turns=session.max_turns,
            turns_count=turns_count,
            last_end_sample=int(getattr(session, "last_end_sample", 0) or 0),
            start_sample=start_sample,
            history_extra_tokens=extra_tokens,
        )

    def _restore_kv_to_checkpoint(self, pre_offset: int, pre_tokens: list[int]) -> None:
        cache = getattr(self, "_prompt_cache", None)
        if not cache:
            return
        cur_off = int(cache[0].offset)
        extra = cur_off - pre_offset
        if extra > 0:
            self._trim_prompt_cache(cache, extra)
        elif extra < 0:
            self._reset_cache()
            return
        if int(cache[0].offset) == pre_offset and hasattr(self, "_cache_tokens"):
            self._cache_tokens = list(pre_tokens)
        else:
            self._reset_cache()

    def commit_pending(self, pending=None) -> bool:
        item = pending if pending is not None else getattr(self, "_pending_commit", None)
        if pending is None:
            self._pending_commit = None
        if not item:
            return False
        session = item["session"]
        if not isinstance(session, _Qwen3Session) or session.max_turns <= 0:
            return False
        history = getattr(session, "history", None)
        if history is not None:
            session.history = deque(
                [*item["active_history"], (item["text_ja"], item["text_zh"])],
                maxlen=max(1, session.max_turns),
            )
            session.turns = len(session.history)
        else:
            session.turns += 1
        if item.get("end_sample") is not None:
            session.last_end_sample = item["end_sample"]
        return True

    def rollback_pending(self, pending=None) -> None:
        item = pending if pending is not None else getattr(self, "_pending_commit", None)
        if pending is None:
            self._pending_commit = None
        if not item:
            return
        if item.get("keep_kv"):
            self._restore_kv_to_checkpoint(item["pre_offset"], item["pre_tokens"])

    def _build_canonical_prompt_ids(self, history: list[tuple[str, str]], text_ja: str) -> list[int] | None:
        if not hasattr(self.tokenizer, "apply_chat_template"):
            return None
        messages = canonical_messages(self.SYSTEM_PROMPT, history, text_ja)
        return canonical_prompt_ids(self.tokenizer, messages)

    def _sync_cache_to_target(self, target_ids: list[int]) -> tuple[list[int], int, int]:
        cache = getattr(self, "_prompt_cache", None)
        if not cache:
            return list(target_ids), 0, 0
        tracked = getattr(self, "_cache_tokens", None)
        if tracked is None or len(tracked) != int(cache[0].offset):
            self._reset_cache()
            tracked = getattr(self, "_cache_tokens", [])
        trim_n, feed_ids = compute_cache_plan(tracked, target_ids)
        if trim_n > 0:
            self._trim_prompt_cache(cache, trim_n)
            del tracked[-trim_n:]
        return feed_ids, len(tracked), trim_n

    def new_session(self):
        self._reset_cache()
        return _Qwen3Session(self, getattr(self, "_context_turns", 0))

    @staticmethod
    def _clean_output(raw: str, *, streaming: bool = False) -> str:
        raw = raw.strip()
        if "</think>" in raw:
            raw = raw.split("</think>", 1)[-1].strip()
        if len(raw) >= 2 and ((raw[0] == '"' and raw[-1] == '"') or (raw[0] == "“" and raw[-1] == "”")):
            raw = raw[1:-1].strip()
        elif raw and raw[0] in ('"', "“") and raw[1:].lstrip().startswith("[S"):
            raw = raw[1:].lstrip()
        raw = _SPEAKER_TAG_RE.sub("", raw)
        raw = _GLOSSARY_HINT_RE.sub("", raw)
        if streaming:
            raw = _GLOSSARY_STREAM_TAIL_RE.sub("", raw)
            raw = _SPEAKER_TAG_TAIL_RE.sub("", raw)
        else:
            raw = _GLOSSARY_TAIL_RE.sub("", raw)
        raw = raw.strip()
        if len(raw) >= 2 and ((raw[0] == '"' and raw[-1] == '"') or (raw[0] == "“" and raw[-1] == "”")):
            raw = raw[1:-1].strip()
        return raw

    def _make_kana_mask_processor(self):
        mx = self._mx

        def _ban_kana(_tokens, logits):
            if not self._kana_token_ids:
                return logits
            vocab = int(logits.shape[-1])
            if self._kana_bias is None or int(self._kana_bias.shape[-1]) != vocab:
                bias = np.zeros((1, vocab), dtype=np.float32)
                valid = [tid for tid in self._kana_token_ids if 0 <= tid < vocab]
                if valid:
                    bias[0, valid] = -1e9
                self._kana_bias = mx.array(bias, dtype=logits.dtype)
            return logits + self._kana_bias

        return _ban_kana

    def _run_prompt_structured(
        self,
        messages,
        *,
        cancel_event: threading.Event | None = None,
        max_tokens: int = 256,
    ) -> dict:
        t0 = time.perf_counter()
        if cancel_event is not None and cancel_event.is_set():
            return {
                "text": "",
                "stop_reason": "cancelled",
                "eos_seen": False,
                "gen_tokens": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
        )
        if getattr(self, "_generate_step", None) is None or getattr(self, "_eos_ids", None) is None:
            raw = self._generate(
                self.model, self.tokenizer, prompt=prompt,
                max_tokens=max_tokens, sampler=self.sampler,
                logits_processors=self.logits_processors, verbose=False,
            )
            return {
                "text": self._clean_output(raw),
                "stop_reason": "no_step_eos_unverified",
                "eos_seen": False,
                "gen_tokens": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        mx = self._mx
        prompt_ids = mx.array(self.tokenizer.encode(prompt, add_special_tokens=False), dtype=mx.int32)

        def _check_cancel(_processed, _total):
            if cancel_event is not None and cancel_event.is_set():
                raise _Cancelled()

        tokens: list[int] = []
        stop_reason = "length_limit"
        eos_seen = False
        try:
            for tok, _ in self._generate_step(
                prompt_ids,
                self.model,
                max_tokens=max_tokens,
                sampler=self.sampler,
                logits_processors=self.logits_processors,
                prefill_step_size=512,
                prompt_progress_callback=_check_cancel if cancel_event is not None else None,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    stop_reason = "cancelled"
                    return {
                        "text": "",
                        "stop_reason": "cancelled",
                        "eos_seen": False,
                        "gen_tokens": len(tokens),
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                tid = int(tok)
                if tid in self._eos_ids:
                    stop_reason = "eos"
                    eos_seen = True
                    break
                tokens.append(tid)
        except _Cancelled:
            return {
                "text": "",
                "stop_reason": "cancelled",
                "eos_seen": False,
                "gen_tokens": len(tokens),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception:
            return {
                "text": "",
                "stop_reason": "error",
                "eos_seen": False,
                "gen_tokens": len(tokens),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        text = self._clean_output(self.tokenizer.decode(tokens))
        return {
            "text": text,
            "stop_reason": stop_reason,
            "eos_seen": eos_seen,
            "gen_tokens": len(tokens),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _run_prompt(self, messages, *, cancel_event: threading.Event | None = None):
        return str(self._run_prompt_structured(messages, cancel_event=cancel_event)["text"])

    def _run_cached_prompt(
        self,
        suffix_str: str,
        cancel_event: threading.Event | None = None,
        *,
        keep_kv: bool = False,
        on_delta=None,
        canonical_ids: list[int] | None = None,
        max_tokens: int = 256,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            self.last_translate_meta = {
                "stop_reason": "cancelled",
                "reused_tokens": 0,
                "trimmed_tokens": 0,
                "fed_tokens": 0,
                "gen_tokens": 0,
                "valid": False,
            }
            if not keep_kv:
                self._reset_cache()
            return ""
        mx = self._mx
        cache = self._prompt_cache
        if canonical_ids is not None:
            feed_list, reused_tokens, trimmed_tokens = self._sync_cache_to_target(canonical_ids)
            suffix_ids = mx.array(feed_list, dtype=mx.int32)
        else:
            if not keep_kv:
                self._reset_cache()
            feed_list = [int(x) for x in self.tokenizer.encode(suffix_str, add_special_tokens=False)]
            suffix_ids = mx.array(feed_list, dtype=mx.int32)
            reused_tokens = int(cache[0].offset) if cache else 0
            trimmed_tokens = 0

        pre_offset = int(cache[0].offset) if cache else 0
        pre_tokens = list(getattr(self, "_cache_tokens", []))

        def _check_cancel(_processed, _total):
            if cancel_event is not None and cancel_event.is_set():
                raise _Cancelled()

        tokens: list[int] = []
        yielded_all: list[int] = []
        last_delta = ""
        stop_reason = "length_limit"
        raised = False
        try:
            for tok, _ in self._generate_step(
                suffix_ids,
                self.model,
                max_tokens=max_tokens,
                sampler=self.sampler,
                logits_processors=self.logits_processors,
                prompt_cache=cache,
                prefill_step_size=512,
                prompt_progress_callback=_check_cancel if cancel_event is not None else None,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    stop_reason = "cancelled"
                    return ""
                tid = int(tok)
                yielded_all.append(tid)
                if tid in self._eos_ids:
                    stop_reason = "eos"
                    break
                tokens.append(tid)
                if on_delta is not None and (len(tokens) % 4 == 0 or len(tokens) == 2):
                    partial = self._clean_output(self.tokenizer.decode(tokens), streaming=True)
                    valid_partial = validate_zh_caption(partial) if partial else None
                    if valid_partial and len(valid_partial) >= 2 and valid_partial != last_delta:
                        last_delta = valid_partial
                        on_delta(valid_partial)
        except _Cancelled:
            stop_reason = "cancelled"
            return ""
        except Exception:
            stop_reason = "error"
            raised = True
            raise
        finally:
            if raised or not keep_kv:
                self._reset_cache()
            elif stop_reason != "eos":
                self._restore_kv_to_checkpoint(pre_offset, pre_tokens)
            elif canonical_ids is not None and hasattr(self, "_cache_tokens"):
                reconciled, _note = reconcile_cache_ledger(
                    pre_tokens, feed_list, yielded_all, pre_offset, int(cache[0].offset)
                )
                if reconciled is None:
                    self._reset_cache()
                else:
                    self._cache_tokens = reconciled
            actual_prompt_tokens = pre_tokens + feed_list if canonical_ids is not None else []
            self.last_translate_meta = {
                "stop_reason": stop_reason,
                "reused_tokens": reused_tokens,
                "trimmed_tokens": trimmed_tokens,
                "fed_tokens": len(feed_list),
                "gen_tokens": len(tokens),
                "valid": False,
                "expected_prompt_ids_hash": token_ids_sha256(canonical_ids) if canonical_ids is not None else None,
                "actual_prompt_ids_hash": token_ids_sha256(actual_prompt_tokens) if canonical_ids is not None else None,
                "cache_offset_before": pre_offset,
                "cache_offset_after": int(cache[0].offset) if cache else 0,
            }
            self._last_kv_checkpoint = (pre_offset, list(pre_tokens))

        out = self._clean_output(self.tokenizer.decode(tokens))
        valid_out = validate_zh_caption(out) if out else None
        invalid_out = (stop_reason != "eos") or (valid_out is None)
        if keep_kv and invalid_out and cache:
            self._restore_kv_to_checkpoint(pre_offset, pre_tokens)

        if stop_reason == "eos" and valid_out is None:
            if out and _KANA.search(out):
                self.last_translate_meta["reject_reason"] = "kana_leak"
            elif out:
                self.last_translate_meta["reject_reason"] = "translation_invalid"
            else:
                self.last_translate_meta["reject_reason"] = "empty"

        self.last_translate_meta["valid"] = not invalid_out
        self.last_translate_meta["cache_offset_after"] = int(cache[0].offset) if cache else 0
        if stop_reason == "cancelled":
            return ""
        return out

    def translate(
        self,
        session,
        text_ja,
        *,
        cancel_event: threading.Event | None = None,
        start_sample: int | None = None,
        end_sample: int | None = None,
        on_delta=None,
        max_tokens: int = 256,
        auto_commit: bool = True,
    ):
        self._pending_commit = None
        if cancel_event is not None and cancel_event.is_set():
            self.last_translate_meta = {
                "stop_reason": "cancelled",
                "reused_tokens": 0,
                "trimmed_tokens": 0,
                "fed_tokens": 0,
                "gen_tokens": 0,
                "valid": False,
            }
            return ""
        has_cache = getattr(self, "_prompt_cache", None) is not None
        is_rolling = has_cache and isinstance(session, _Qwen3Session) and session.max_turns > 0
        t_start = time.perf_counter()
        active_history: list[tuple[str, str]] = []
        if is_rolling:
            active_history, hist_reason = self._select_effective_history(session, start_sample=start_sample)
            if hist_reason == "gap_reset":
                prompt_suffix = text_ja + self._suffix_tail
            elif hist_reason == "rolling_trim":
                replay_prefix = "".join(
                    f"{h_ja}{self._suffix_tail}{h_zh}{self._next_turn_prefix}"
                    for h_ja, h_zh in active_history
                )
                prompt_suffix = replay_prefix + text_ja + self._suffix_tail
            else:
                turn_prefix = self._next_turn_prefix if active_history else ""
                prompt_suffix = turn_prefix + text_ja + self._suffix_tail

            canonical_ids = self._build_canonical_prompt_ids(active_history, text_ja)
            raw = self._run_cached_prompt(
                prompt_suffix,
                cancel_event=cancel_event,
                keep_kv=True,
                on_delta=on_delta,
                canonical_ids=canonical_ids,
                max_tokens=max_tokens,
            )
            pre_offset, pre_tokens = getattr(self, "_last_kv_checkpoint", (0, []))
        elif has_cache:
            canonical_ids = self._build_canonical_prompt_ids([], text_ja)
            raw = self._run_cached_prompt(
                text_ja + self._suffix_tail,
                cancel_event=cancel_event,
                keep_kv=False,
                on_delta=on_delta,
                canonical_ids=canonical_ids,
                max_tokens=max_tokens,
            )
            pre_offset, pre_tokens = getattr(self, "_last_kv_checkpoint", (0, []))
        else:
            prompt_res = self._run_prompt_structured(
                [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": f"请翻译以下日语台词为简体中文：\n{text_ja}"},
                ],
                cancel_event=cancel_event,
                max_tokens=max_tokens,
            )
            raw = str(prompt_res["text"])
            valid_raw = validate_zh_caption(raw) if raw else None
            self.last_translate_meta = {
                "stop_reason": prompt_res["stop_reason"],
                "eos_seen": bool(prompt_res["eos_seen"]),
                "reused_tokens": 0,
                "trimmed_tokens": 0,
                "fed_tokens": 0,
                "gen_tokens": int(prompt_res["gen_tokens"]),
                "latency_ms": float(prompt_res["latency_ms"]),
                "valid": bool(
                    valid_raw is not None
                    and prompt_res["eos_seen"]
                    and prompt_res["stop_reason"] == "eos"
                ),
            }
            pre_offset, pre_tokens = 0, []

        if cancel_event is not None and cancel_event.is_set():
            if has_cache:
                self._restore_kv_to_checkpoint(pre_offset, pre_tokens)
            self.last_translate_meta = {
                **getattr(self, "last_translate_meta", {}),
                "stop_reason": "cancelled",
                "valid": False,
            }
            return ""
        parent_meta = dict(getattr(self, "last_translate_meta", None) or {})
        stop_reason = parent_meta.get("stop_reason", "eos")
        if raw and stop_reason == "eos" and _KANA.search(raw):
            parent_tokens = int(parent_meta.get("gen_tokens", 0))
            parent_lat = float(parent_meta.get("latency_ms", round((time.perf_counter() - t_start) * 1000.0, 2)))
            rep = self._run_prompt_structured(
                [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": f"{self.REPAIR_PROMPT}原文：{text_ja}\n上次含假名草稿：{raw}"},
                ],
                cancel_event=cancel_event,
                max_tokens=max_tokens,
            )
            rep_text = str(rep["text"])
            rep_kana = bool(_KANA.search(rep_text)) if rep_text else False
            rep_valid_zh = validate_zh_caption(rep_text) if rep_text else None
            rep_valid = bool(rep_valid_zh is not None and rep["eos_seen"] and rep["stop_reason"] == "eos")
            rep_lat = float(rep["latency_ms"])
            self.last_translate_meta = {
                **parent_meta,
                "parent_gen_tokens": parent_tokens,
                "parent_latency_ms": parent_lat,
                "repair_attempted": True,
                "repair_stop_reason": rep["stop_reason"],
                "repair_eos_seen": bool(rep["eos_seen"]),
                "repair_gen_tokens": int(rep["gen_tokens"]),
                "repair_latency_ms": rep_lat,
                "total_latency_ms": round(parent_lat + rep_lat, 2),
                "gen_tokens": parent_tokens + int(rep["gen_tokens"]),
                "stop_reason": "eos" if rep_valid else str(rep["stop_reason"]),
                "eos_seen": bool(rep["eos_seen"]),
                "repaired": rep_valid,
                "valid": rep_valid,
            }
            if rep_kana:
                self.last_translate_meta["kana_leak"] = True
                self.last_translate_meta["reject_reason"] = "kana_leak"
            elif rep_text and rep_valid_zh is None:
                self.last_translate_meta["reject_reason"] = "translation_invalid"
            if not rep_valid:
                return ""
            if is_rolling:
                pending = {
                    "session": session,
                    "active_history": active_history,
                    "text_ja": text_ja,
                    "text_zh": rep_valid_zh,
                    "end_sample": end_sample,
                    "keep_kv": True,
                    "pre_offset": pre_offset,
                    "pre_tokens": pre_tokens,
                }
                if auto_commit:
                    self.commit_pending(pending)
                else:
                    self._pending_commit = pending
            return rep_valid_zh

        valid_final = validate_zh_caption(raw) if raw else None
        if stop_reason != "eos" or valid_final is None:
            return ""
        if is_rolling:
            pending = {
                "session": session,
                "active_history": active_history,
                "text_ja": text_ja,
                "text_zh": valid_final,
                "end_sample": end_sample,
                "keep_kv": True,
                "pre_offset": pre_offset,
                "pre_tokens": pre_tokens,
            }
            if auto_commit:
                self.commit_pending(pending)
            else:
                self._pending_commit = pending
        return valid_final

    def translate_draft(
        self,
        session,
        text_ja: str,
        *,
        cancel_event: threading.Event | None = None,
        start_sample: int | None = None,
    ) -> str:
        """Non-mutating KV cache peek for streaming draft previews."""
        if not text_ja or (cancel_event is not None and cancel_event.is_set()):
            return ""
        cache = getattr(self, "_prompt_cache", None)
        if cache is None:
            return ""
        mx = self._mx
        prior_history, _ = self._select_effective_history(session, start_sample=start_sample)
        canonical_ids = self._build_canonical_prompt_ids(prior_history, text_ja)
        if canonical_ids is not None:
            feed_list, _, _ = self._sync_cache_to_target(canonical_ids)
            base_offset = int(cache[0].offset)
            base_tokens = list(getattr(self, "_cache_tokens", []))
            suffix_ids = mx.array(feed_list, dtype=mx.int32)
        else:
            base_offset = int(cache[0].offset)
            base_tokens = list(getattr(self, "_cache_tokens", []))
            turns_count = len(prior_history) if prior_history else int(getattr(session, "turns", 0))
            if not prior_history and turns_count == 0 and base_offset > self._prefix_len:
                self._reset_cache()
                base_offset = int(cache[0].offset)
                base_tokens = list(getattr(self, "_cache_tokens", []))
            turn_prefix = self._next_turn_prefix if base_offset > self._prefix_len else ""
            suffix_ids = mx.array(
                self.tokenizer.encode(turn_prefix + text_ja + self._suffix_tail, add_special_tokens=False),
                dtype=mx.int32,
            )

        def _check_cancel(_processed, _total):
            if cancel_event is not None and cancel_event.is_set():
                raise _Cancelled()

        tokens: list[int] = []
        hit_eos = False
        try:
            for tok, _ in self._generate_step(
                suffix_ids,
                self.model,
                max_tokens=96,
                sampler=self.sampler,
                logits_processors=self.logits_processors,
                prompt_cache=cache,
                prefill_step_size=512,
                prompt_progress_callback=_check_cancel if cancel_event is not None else None,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    return ""
                tid = int(tok)
                if tid in self._eos_ids:
                    hit_eos = True
                    break
                tokens.append(tid)
        except _Cancelled:
            return ""
        finally:
            extra = int(cache[0].offset) - base_offset
            if extra > 0:
                self._trim_prompt_cache(cache, extra)
            if hasattr(self, "_cache_tokens") and int(cache[0].offset) == base_offset:
                self._cache_tokens = base_tokens

        if not hit_eos:
            return ""
        out = self._clean_output(self.tokenizer.decode(tokens))
        return validate_zh_caption(out) or ""


class HyMt3Translator(Qwen3Translator):
    """Hy-MT3-1.8B-MLX translator reusing Qwen3Translator's kana mask and KV ledger contract."""

    REPETITION_PENALTY = 1.05
    TURN_END_PREFIX = "<｜hy_place▁holder▁no▁2｜><｜hy_User｜>请翻译以下日语台词为简体中文：\n"
    EXPECTED_EOS_IDS = frozenset({120020})
    SYSTEM_PROMPT = (
        "你是专业日剧字幕翻译，将日语口语台词译为自然流畅的简体中文。只输出中文译文，不要解释。\n"
        "规则：1. 严禁保留任何平假名或片假名；2. 忠实保留数字、分数（如「X分のY」译为「X分之Y」）、否定与授受关系；"
        "3. 准确保留引号内的转述原意。"
    )


class HyTranslator:
    def __init__(self, snapshot):
        from whisperlivekit.translation_mlx_llm_mt import MlxLlmTranslation, MTX_MODEL_CONFIGS

        key = f"subtitle-hy-{snapshot.name}"
        MTX_MODEL_CONFIGS[key] = replace(MTX_MODEL_CONFIGS["hy-mt2-1.8b-4bit"],
                                        repo=str(snapshot), revision=None)
        self.engine = MlxLlmTranslation(model_id=key, source_language="ja", target_language="zh-cn")

    def new_session(self):
        return self.engine.new_session()

    @staticmethod
    def translate(session, text_ja):
        return session._translate_text(text_ja)


class LocalBackend:
    def __init__(self, cache: Path, profile):
        hub = cache / "hub"
        self.profile = profile
        self.uses_mlx_asr = profile.asr.type == "qwen3_asr_mlx"
        self.uses_speech_cpp_asr = profile.asr.type == "speech_cpp_nemo"
        self.uses_gpu_speech_cpp = self.uses_speech_cpp_asr and getattr(profile.asr, "device", "cpu") == "gpu"
        self.uses_ane_asr = self.uses_speech_cpp_asr and getattr(profile.asr, "device", "cpu") == "ane"
        self.uses_gpu_scheduler = self.uses_mlx_asr or self.uses_gpu_speech_cpp
        self.vad_path = cache / "reazonspeech-assets/silero_vad.onnx"

        if self.uses_mlx_asr:
            self.asr_path = hub / "models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots" / profile.asr.model_revision
            asr_files = (
                self.asr_path / "config.json",
                self.asr_path / "model.safetensors",
                self.asr_path / "tokenizer_config.json",
            )
        elif self.uses_speech_cpp_asr:
            self.speech_dylib_path = cache / "speech-cpp/libspeech.dylib"
            self.asr_path = cache / "speech-cpp" / profile.asr.model_file
            asr_files = (self.speech_dylib_path, self.asr_path)
        else:
            self.asr_path = hub / "models--reazon-research--reazonspeech-k2-v2/snapshots" / profile.asr.model_revision
            asr_files = tuple(self.asr_path / f for f in MODEL_FILES)

        if profile.mt.type == "qwen3_mt_mlx":
            self.mt_path = hub / "models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots" / profile.mt.model_revision
            mt_files = (
                self.mt_path / "config.json",
                self.mt_path / "model.safetensors",
                self.mt_path / "tokenizer.json",
            )
        elif profile.mt.type == "hy_mt3_mlx":
            self.mt_path = hub / "models--Xylolabs--Hy-MT3-1.8B-MLX-8bit/snapshots" / profile.mt.model_revision
            mt_files = (
                self.mt_path / "config.json",
                self.mt_path / "model.safetensors",
                self.mt_path / "tokenizer.json",
            )
        else:
            self.mt_path = hub / "models--mlx-community--Hy-MT2-1.8B-4bit/snapshots" / profile.mt.model_revision
            mt_files = (
                self.mt_path / "config.json",
                self.mt_path / "model.safetensors",
                self.mt_path / "tokenizer.json",
            )

        self.uses_speaker_tracker = bool(getattr(profile.mt, "pass_speaker", False))
        self.wespeaker_dir = cache / "wespeaker"
        self.speaker_dylib_path = (
            self.wespeaker_dir / WeSpeakerCoreMlBridge.DYLIB_NAME if self.uses_speaker_tracker else None
        )
        self.speaker_model_path = (
            self.wespeaker_dir / WeSpeakerCoreMlBridge.MODEL_DIR_NAME if self.uses_speaker_tracker else None
        )
        self.speaker_bridge = None
        refiner_cfg = getattr(profile, "refiner", None)
        self.refiner_cfg = refiner_cfg
        self.uses_cohere_refiner = bool(refiner_cfg is not None and refiner_cfg.enabled)
        self.refiner_dir = cache / "cohere-asr"
        self.refiner_path = (
            self.refiner_dir / "models--CohereLabs--cohere-transcribe-2.0/snapshots" / refiner_cfg.model_revision
            if self.uses_cohere_refiner
            else None
        )
        self.refiner_quant_dir = self.refiner_dir / "quantized" if self.uses_cohere_refiner else None
        self.refiner = None
        extra_missing = []
        if self.uses_speaker_tracker:
            if not self.speaker_dylib_path.is_file():
                extra_missing.append(self.speaker_dylib_path)
            if not self.speaker_model_path.is_dir():
                extra_missing.append(self.speaker_model_path)
        if self.uses_cohere_refiner and self.refiner_path is not None:
            for fname in COHERE_REQUIRED_FILES:
                fpath = self.refiner_path / fname
                if not fpath.is_file():
                    extra_missing.append(fpath)
        self.missing = [f for f in (*asr_files, self.vad_path, *mt_files) if not f.is_file()] + extra_missing
        self.vad_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="subtitle-vad")
        self.asr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="subtitle-asr")
        self.mt_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="subtitle-mt")
        self.lock = asyncio.Lock()
        self._gpu_fallback_lock = threading.Lock()
        self.recognizer = None
        self.translator = None

    @property
    def ane_runtime_active(self) -> bool:
        return self.uses_ane_asr and (
            self.recognizer is None or bool(getattr(self.recognizer, "ane_active", True))
        )

    async def available(self):
        return not self.missing

    async def warmup(self):
        if self.missing:
            raise BackendError("profile_unavailable", "not_ready")
        async with self.lock:
            if self.translator is not None:
                return
            if hashlib.sha256(self.vad_path.read_bytes()).hexdigest() != VAD_SHA:
                raise ValueError("Silero VAD checksum mismatch")
            loop = asyncio.get_running_loop()
            if self.recognizer is None:
                if self.uses_mlx_asr:
                    # Bind all MLX models (including MLX ASR) to mt_pool so Metal runs on one persistent thread.
                    self.recognizer = await loop.run_in_executor(
                        self.mt_pool, Qwen3AsrRecognizer, self.asr_path, self.vad_path, self.profile.asr)
                elif self.uses_speech_cpp_asr:
                    self.recognizer = await loop.run_in_executor(
                        self.asr_pool, SpeechCppNeMoRecognizer,
                        self.speech_dylib_path, self.asr_path, self.vad_path, self.profile.asr)
                else:
                    self.recognizer = await loop.run_in_executor(
                        self.asr_pool, ReazonRecognizer, self.asr_path, self.vad_path, self.profile.asr)
            if self.uses_speaker_tracker and self.speaker_bridge is None:
                self.speaker_bridge = await loop.run_in_executor(
                    self.asr_pool, WeSpeakerCoreMlBridge, self.wespeaker_dir
                )
            if self.profile.mt.type in ("qwen3_mt_mlx", "hy_mt3_mlx"):
                ctx_turns = getattr(self.profile.mt, "context_turns", 2)
                pass_spk = bool(getattr(self.profile.mt, "pass_speaker", False))
                has_glossary = bool(getattr(self.profile.mt, "glossary", None))
                translator_cls = Qwen3Translator if self.profile.mt.type == "qwen3_mt_mlx" else HyMt3Translator
                self.translator = await loop.run_in_executor(
                    self.mt_pool,
                    lambda: _call_with_cancel(
                        translator_cls,
                        self.mt_path,
                        cancel_event=None,
                        context_turns=ctx_turns,
                        pass_speaker=pass_spk,
                        has_glossary=has_glossary,
                    ),
                )
            else:
                self.translator = await loop.run_in_executor(self.mt_pool, HyTranslator, self.mt_path)
            if self.uses_cohere_refiner and self.refiner is None:
                from .cohere_asr.refiner import CohereLongWindowRefiner

                rcfg = self.refiner_cfg
                self.refiner = await loop.run_in_executor(
                    self.mt_pool,
                    lambda: CohereLongWindowRefiner(
                        self.refiner_path,
                        self.refiner_quant_dir,
                        quant_mode=rcfg.quant_mode,
                        compute_dtype=rcfg.compute_dtype,
                        language=rcfg.language,
                        transcript_mode=rcfg.transcript_mode,
                    ),
                )

    async def open(self, emit, *, record=None):
        await self.warmup()
        loop = asyncio.get_running_loop()
        vad_pool = self.vad_pool if self.uses_speech_cpp_asr else self.asr_pool
        vad = await loop.run_in_executor(vad_pool, self.recognizer.new_vad)
        translation = await loop.run_in_executor(self.mt_pool, self.translator.new_session)
        return LocalSession(self, vad, translation, emit, record)

    async def aclose(self):
        if self.refiner is not None and hasattr(self.refiner, "close"):
            await asyncio.get_running_loop().run_in_executor(self.mt_pool, self.refiner.close)
            self.refiner = None
        if self.speaker_bridge is not None and hasattr(self.speaker_bridge, "close"):
            await asyncio.get_running_loop().run_in_executor(self.asr_pool, self.speaker_bridge.close)
            self.speaker_bridge = None
        if self.recognizer is not None and hasattr(self.recognizer, "close"):
            pool = self.mt_pool if self.uses_mlx_asr else self.asr_pool
            await asyncio.get_running_loop().run_in_executor(pool, self.recognizer.close)
        await asyncio.to_thread(self.vad_pool.shutdown)
        await asyncio.to_thread(self.asr_pool.shutdown)
        await asyncio.to_thread(self.mt_pool.shutdown)


class LocalSession:
    MAX_QUEUED_AUDIO_S = 20.0

    def __init__(self, backend, vad, translation, emit, record):
        self.backend = backend
        self.vad = vad
        self.segmenter = _SmartSegmenter(
            vad,
            max_segment_s=getattr(backend.profile.asr, "max_segment_s", 0.0),
            overlap_ms=getattr(backend.profile.asr, "overlap_ms", 350),
            vad_preroll_ms=getattr(backend.profile.asr, "vad_preroll_ms", 200),
            vad_postroll_ms=getattr(backend.profile.asr, "vad_postroll_ms", 100),
        )
        self.translation = translation
        self.emit = emit
        self.asr_work = self.mt_work = None
        self.closed = False
        self.cancelled = threading.Event()
        self.pending = asyncio.Queue(maxsize=4)
        self.record = record
        self.segment_ids = count(1)
        self._last_ja = ""
        self._last_asr_tok_sample = 0
        self._delta_tasks: set[asyncio.Task] = set()
        self._draft_interval_s = float(getattr(backend.profile.asr, "draft_interval_s", 0.0))
        self._pending_draft: _DraftSnapshot | None = None
        self._draft_gen = 0
        self._active_draft_cancel: threading.Event | None = None
        self._last_final_end_sample = 0
        self._last_draft_ja = ""
        self._active_draft_best: _DraftHypothesis | None = None
        self._last_mt_drop_reason: str | None = None
        self._preview_emitted = False
        self._preview_span: tuple[int, int] = (0, 0)
        self._right_replace_anchor: tuple[int, int, str] | None = None
        self._spec_gen = 0
        self._active_spec_cancel: threading.Event | None = None
        self._pending_spec: _EmittedChunk | None = None
        self._inflight_spec: tuple[_EmittedChunk, int, threading.Event] | None = None
        self._spec_result: _SpeculativeAsrResult | None = None
        refiner_obj = getattr(backend, "refiner", None)
        refiner_cfg = getattr(backend.profile, "refiner", None)
        self._refiner_accum: RefinerWindowAccumulator | None = (
            RefinerWindowAccumulator(
                min_window_s=refiner_cfg.min_window_s if refiner_cfg is not None else 8.0,
                max_window_s=refiner_cfg.max_window_s if refiner_cfg is not None else 16.0,
            )
            if refiner_obj is not None
            else None
        )
        self._refiner_gen = 0
        self._active_refiner_cancel: threading.Event | None = None
        self._pending_refiner: RefinerWindow | None = None
        self._refiner_work = None
        self._refiner_final_flushed = False
        mt_cfg = getattr(backend.profile, "mt", None)
        if getattr(mt_cfg, "type", "") == "hy_mt2_mlx":
            self._pass_speaker = False
            self._glossary: dict[str, str] = {}
            self._speaker_tracker: SpeakerIdentityTracker | None = None
        else:
            self._pass_speaker = bool(getattr(mt_cfg, "pass_speaker", False))
            raw_glossary = getattr(mt_cfg, "glossary", None)
            self._glossary = dict(raw_glossary) if isinstance(raw_glossary, dict) else {}
            speaker_bridge = getattr(backend, "speaker_bridge", None)
            self._speaker_tracker = (
                SpeakerIdentityTracker(speaker_bridge) if (self._pass_speaker and speaker_bridge is not None) else None
            )
        ane_runtime = bool(backend.uses_ane_asr and getattr(backend, "ane_runtime_active", True))
        self._use_ane_parallel = ane_runtime
        self._use_gpu_serial = bool(backend.uses_gpu_scheduler or (backend.uses_ane_asr and not ane_runtime))

        if self._use_gpu_serial:
            self._asr_queue: deque[_PendingAudio] = deque()
            self._mt_queue: deque[RecognizedSegment] = deque()
            self._queued_audio_s = 0.0
            self._input_done = False
            self._work_ready = asyncio.Event()
            self.mt_task = asyncio.create_task(self._run_mlx_scheduler())
            self._cpp_asr_task = None
        elif self._use_ane_parallel:
            self._asr_queue: deque[_PendingAudio] = deque()
            self._mt_queue: deque[RecognizedSegment] = deque()
            self._queued_audio_s = 0.0
            self._asr_input_done = False
            self._mt_input_done = False
            self._ane_asr_ready = asyncio.Event()
            self._ane_mt_ready = asyncio.Event()
            self._ane_mt_idle = asyncio.Event()
            self._ane_mt_idle.set()
            self._pending_draft_ja: tuple[_DraftSnapshot, str, int, threading.Event] | None = None
            self._cpp_asr_task = asyncio.create_task(self._run_ane_asr())
            self.mt_task = asyncio.create_task(self._run_ane_mt_scheduler())
        elif self.backend.uses_speech_cpp_asr:
            self._cpp_asr_queue: asyncio.Queue[_PendingAudio | None] = asyncio.Queue(maxsize=8)
            self._cpp_asr_task = asyncio.create_task(self._run_cpp_asr())
            self.mt_task = asyncio.create_task(self.run_translation())
        else:
            self._cpp_asr_task = None
            self.mt_task = asyncio.create_task(self.run_translation())

    def _cancel_active_draft(self) -> None:
        self._draft_gen += 1
        if self._active_draft_cancel is not None:
            self._active_draft_cancel.set()
            self._active_draft_cancel = None

    def _begin_draft_token(self) -> tuple[int, threading.Event]:
        self._cancel_active_draft()
        ev = threading.Event()
        self._active_draft_cancel = ev
        return self._draft_gen, ev

    def _cancel_speculative(self) -> None:
        self._spec_gen += 1
        if self._active_spec_cancel is not None:
            self._active_spec_cancel.set()
            self._active_spec_cancel = None
        self._pending_spec = None
        self._inflight_spec = None
        self._spec_result = None

    def _begin_spec_token(self) -> tuple[int, threading.Event]:
        self._cancel_speculative()
        ev = threading.Event()
        self._active_spec_cancel = ev
        return self._spec_gen, ev

    def _cancel_active_refiner(self) -> None:
        self._refiner_gen += 1
        if self._active_refiner_cancel is not None:
            self._active_refiner_cancel.set()
            self._active_refiner_cancel = None

    def _begin_refiner_token(self) -> tuple[int, threading.Event]:
        self._cancel_active_refiner()
        ev = threading.Event()
        self._active_refiner_cancel = ev
        return self._refiner_gen, ev

    def _enqueue_refiner_segment(self, item: _PendingAudio, text_ja: str) -> None:
        if self._refiner_accum is None or self.cancelled.is_set():
            return
        self._cancel_active_refiner()
        owned = _slice_owned_pcm(
            item.samples,
            start_sample=item.start_sample,
            dedup_before_sample=item.dedup_before_sample,
        )
        if owned.size == 0:
            return
        owned_start = max(item.start_sample, item.dedup_before_sample)
        self._refiner_accum.append(item.segment_id, owned_start, item.end_sample, text_ja, owned)
        win = self._refiner_accum.pop_ready()
        if win is not None:
            prev = self._pending_refiner
            if prev is not None and self.record:
                self.record(
                    "refiner_cancelled",
                    window_id=prev.window_id,
                    segment_ids=list(prev.segment_ids),
                    start_sample=prev.start_sample,
                    end_sample=prev.end_sample,
                    status="superseded",
                )
            self._pending_refiner = win

    async def _run_refiner_window(
        self,
        loop: asyncio.AbstractEventLoop,
        win: RefinerWindow,
        gpu_lock,
    ) -> None:
        refiner = getattr(self.backend, "refiner", None)
        if refiner is None or self.cancelled.is_set():
            return
        ref_gen, ref_cancel = self._begin_refiner_token()
        dur_s = round(win.samples.size / RATE, 3)
        if self.record:
            self.record(
                "refiner_start",
                window_id=win.window_id,
                segment_ids=list(win.segment_ids),
                start_sample=win.start_sample,
                end_sample=win.end_sample,
                dur_s=dur_s,
            )

        def _exec_refiner(w=win, ev=ref_cancel):
            with (gpu_lock if gpu_lock is not None else nullcontext()):
                return refiner.refine(w.samples, cancel_event=ev)

        res = None
        err_msg: str | None = None
        try:
            self._refiner_work = loop.run_in_executor(self.backend.mt_pool, _exec_refiner)
            res = await asyncio.shield(self._refiner_work)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        finally:
            if self._active_refiner_cancel is ref_cancel:
                self._active_refiner_cancel = None
        if self.cancelled.is_set() or ref_cancel.is_set() or ref_gen != self._refiner_gen:
            if self.record:
                self.record(
                    "refiner_cancelled",
                    window_id=win.window_id,
                    segment_ids=list(win.segment_ids),
                    start_sample=win.start_sample,
                    end_sample=win.end_sample,
                    status=getattr(res, "status", "cancelled") if err_msg is None else "error",
                )
            return
        if err_msg is not None or res is None:
            if self.record:
                self.record(
                    "refiner_end",
                    window_id=win.window_id,
                    segment_ids=list(win.segment_ids),
                    start_sample=win.start_sample,
                    end_sample=win.end_sample,
                    dur_s=dur_s,
                    nemo_ja=win.nemo_ja,
                    cohere_ja="",
                    changed=False,
                    status="error",
                    enc_ms=0.0,
                    dec_ms=0.0,
                    total_ms=0.0,
                    num_tokens=0,
                    error=err_msg or "refiner_missing_result",
                )
            return
        if self.record:
            fields = {
                "window_id": win.window_id,
                "segment_ids": list(win.segment_ids),
                "start_sample": win.start_sample,
                "end_sample": win.end_sample,
                "dur_s": dur_s,
                "nemo_ja": win.nemo_ja,
                "cohere_ja": res.text,
                "changed": bool(res.status in ("ok", "empty") and res.text != win.nemo_ja),
                "status": res.status,
                "enc_ms": round(res.enc_ms, 2),
                "dec_ms": round(res.dec_ms, 2),
                "total_ms": round(res.total_ms, 2),
                "num_tokens": res.num_tokens,
            }
            if res.error:
                fields["error"] = res.error
            self.record("refiner_end", **fields)

    @staticmethod
    def _spec_matches(
        chunk_start: int,
        chunk_end: int,
        chunk_dedup: int,
        chunk_samples: np.ndarray,
        spec_start: int,
        spec_end: int,
        spec_dedup: int,
        spec_samples: np.ndarray,
    ) -> bool:
        return (
            chunk_start == spec_start
            and chunk_end == spec_end
            and chunk_dedup == spec_dedup
            and len(chunk_samples) == len(spec_samples)
            and bool(np.array_equal(chunk_samples, spec_samples))
        )

    def _consume_spec_result(
        self,
        item: _PendingAudio,
        prev_tok: int,
        prev_ja: str,
    ) -> _SpeculativeAsrResult | None:
        res = self._spec_result
        self._spec_result = None
        if res is None or item.cut_reason != "energy_valley":
            return None
        if prev_tok != res.prev_last_tok_sample or prev_ja != res.prev_ja:
            return None
        if not self._spec_matches(
            item.start_sample,
            item.end_sample,
            item.dedup_before_sample,
            item.samples,
            res.start_sample,
            res.end_sample,
            res.dedup_before_sample,
            res.samples,
        ):
            return None
        return res

    async def _finalize_pending_mt(self, commit: bool) -> None:
        tr = self.backend.translator
        fn = getattr(tr, "commit_pending" if commit else "rollback_pending", None)
        if not callable(fn):
            return
        mt_pool = getattr(self.backend, "mt_pool", None)
        gpu_lock = getattr(self.backend, "_gpu_fallback_lock", None) if self._use_ane_parallel else None

        def _run():
            with (gpu_lock if gpu_lock is not None else nullcontext()):
                fn()

        if mt_pool is not None:
            try:
                await asyncio.get_running_loop().run_in_executor(mt_pool, _run)
                return
            except RuntimeError:
                pass
        _run()

    async def _emit_mt_result(self, segment: RecognizedSegment, translated: str) -> None:
        if self.cancelled.is_set():
            await self._finalize_pending_mt(commit=False)
            return
        self._preview_emitted = False
        if translated:
            accepted = await self.emit(
                Caption(segment.start_sample, segment.end_sample, translated, segment.segment_id)
            )
            if accepted is False:
                await self._finalize_pending_mt(commit=False)
            else:
                await self._finalize_pending_mt(commit=True)
        else:
            await self._finalize_pending_mt(commit=False)
            await self.emit(
                CaptionDiscard(
                    segment.start_sample,
                    segment.end_sample,
                    self._last_mt_drop_reason or "empty",
                    segment.segment_id,
                )
            )

    def _schedule_delta(self, segment: RecognizedSegment, partial: str):
        if self.cancelled.is_set() or not partial:
            return
        task = asyncio.create_task(
            self.emit(
                CaptionDelta(
                    segment.start_sample,
                    segment.end_sample,
                    partial,
                    segment.segment_id,
                    kind="final_token_stream",
                )
            )
        )
        self._delta_tasks.add(task)
        task.add_done_callback(self._delta_tasks.discard)

    async def _drain_deltas(self):
        await asyncio.sleep(0)
        if self._delta_tasks:
            await asyncio.gather(*list(self._delta_tasks), return_exceptions=True)

    def _asr_trace_fields(self) -> dict:
        meta = getattr(self.backend.recognizer, "last_decode_meta", None)
        if not isinstance(meta, dict):
            return {}
        fields: dict = {}
        if meta.get("backend"):
            fields["asr_backend"] = meta["backend"]
        if meta.get("fallback_reason"):
            fields["fallback_reason"] = meta["fallback_reason"]
        if meta.get("bgm_filtered"):
            fields["bgm_filtered"] = meta["bgm_filtered"]
        if meta.get("timings"):
            fields["ane_timings"] = meta["timings"]
        return fields

    def _prepare_asr_watermark(self, dedup_before_sample: int) -> tuple[int, str]:
        if dedup_before_sample == 0:
            self._last_asr_tok_sample = 0
            return 0, ""
        return self._last_asr_tok_sample, self._last_ja

    def _commit_asr_watermark(
        self,
        item: _PendingAudio,
        text: str,
        *,
        primary_timing: bool = True,
        verification: dict | None = None,
    ) -> None:
        meta = getattr(self.backend.recognizer, "last_decode_meta", None)
        tok_end = int(meta.get("last_token_end_sample", 0) or 0) if primary_timing and isinstance(meta, dict) else 0
        if _has_meaningful_ja(text):
            self._last_ja = text
            self._last_asr_tok_sample = 0 if item.cut_reason in ("vad_tail", "vad_natural") else tok_end
            if isinstance(verification, dict) and verification.get("right_selected") is True:
                new_tail = last_alnum_char(text)
                old_tail = last_alnum_char(str(verification.get("owned_read", "")))
                anchor_tok = int(meta.get("last_token_end_sample", 0) or 0) if isinstance(meta, dict) else 0
                self._right_replace_anchor = (
                    (item.end_sample, anchor_tok, new_tail) if (new_tail and new_tail != old_tail) else None
                )
            else:
                self._right_replace_anchor = None
        else:
            self._last_asr_tok_sample = 0
            self._right_replace_anchor = None
            if item.dedup_before_sample == 0:
                self._last_ja = ""

    def _record_draft_candidate(self, snap: _DraftSnapshot, draft_ja: str) -> None:
        if not _has_meaningful_ja(draft_ja):
            return
        curr_len = len(_NON_SPEECH_STRIP.sub("", draft_ja))
        best_len = (
            len(_NON_SPEECH_STRIP.sub("", self._active_draft_best.text_ja))
            if self._active_draft_best is not None
            else 0
        )
        if self._active_draft_best is None or curr_len >= best_len:
            meta = getattr(self.backend.recognizer, "last_decode_meta", None)
            boundary = snap.dedup_before_sample
            owned_boundary = None
            if (boundary > 0 and isinstance(meta, dict) and meta.get("backend") == "ane"
                    and (meta.get("last_token_end_sample") or 0) >= boundary):
                owned_boundary = boundary
            self._active_draft_best = _DraftHypothesis(
                snap.start_sample, snap.end_sample, draft_ja, owned_boundary
            )

    def _decode_owned_speech(self, item: _PendingAudio, gpu_lock) -> tuple[str, dict]:
        # The first decode can legitimately have emitted only older tokens.
        # Verify speech from new PCM alone, keeping the same absolute time axis.
        boundary = item.dedup_before_sample
        owned = _slice_owned_pcm(item.samples, start_sample=item.start_sample, dedup_before_sample=boundary)
        rec = self.backend.recognizer
        gate = rec._get_speech_gate()
        if self.cancelled.is_set() or gate is None:
            return "", {"status": "unavailable"}
        if not gate.has_speech(owned):
            return "", {"status": "no_speech"}
        text = rec.decode(
            owned, start_sample=boundary, dedup_before_sample=boundary,
            end_before_sample=item.end_sample, cancel_event=self.cancelled, gpu_lock=gpu_lock,
        )
        pos = rec.last_decode_meta.get("last_token_end_sample") or 0
        verified = boundary <= pos < item.end_sample and _has_meaningful_ja(text)
        fields = self._asr_trace_fields()
        base = text if verified else ""
        right = item.right_pcm
        if (
            base
            and right is not None
            and FRAME_SAMPLES <= len(right) <= MAX_RIGHT_SAMPLES
            and item.end_sample + len(right) <= item.consumed_sample
            and fields.get("asr_backend") == "ane"
            and getattr(rec, "ane_active", False)
            and not self.cancelled.is_set()
        ):
            ane_obj = getattr(rec, "_ane", None)
            base_meta = dict(rec.last_decode_meta)
            base_tokens = getattr(ane_obj, "last_timed_tokens", ())
            joined = np.concatenate((owned, right))
            right_started = time.monotonic()
            try:
                alternative = rec.decode(
                    joined,
                    start_sample=boundary,
                    dedup_before_sample=boundary,
                    end_before_sample=item.end_sample,
                    cancel_event=self.cancelled,
                    gpu_lock=gpu_lock,
                )
            except Exception as exc:
                rec.last_decode_meta = base_meta
                if ane_obj is not None:
                    ane_obj.last_timed_tokens = base_tokens
                fields = {
                    **fields,
                    "right_context_samples": len(right),
                    "right_context_consumed_sample": item.consumed_sample,
                    "right_context_waited_samples": 0,
                    "owned_read": base,
                    "right_read": "",
                    "right_selected": False,
                    "right_error": type(exc).__name__,
                    "right_decode_ms": round((time.monotonic() - right_started) * 1000, 2),
                }
            else:
                if self.cancelled.is_set():
                    rec.last_decode_meta = base_meta
                    if ane_obj is not None:
                        ane_obj.last_timed_tokens = base_tokens
                    return "", {"status": "cancelled"}
                right_pos = rec.last_decode_meta.get("last_token_end_sample") or 0
                right_tokens = getattr(ane_obj, "last_timed_tokens", ())
                use_right = (
                    rec.last_decode_meta.get("backend") == "ane"
                    and boundary <= right_pos < item.end_sample
                    and _has_meaningful_ja(alternative)
                    and choose_right(base, alternative, base_tokens, right_tokens, boundary, item.end_sample)
                )
                right_fields = self._asr_trace_fields()
                right_ms = round((time.monotonic() - right_started) * 1000, 2)
                if not use_right:
                    rec.last_decode_meta = base_meta
                    if ane_obj is not None:
                        ane_obj.last_timed_tokens = base_tokens
                fields = {
                    **(right_fields if use_right else fields),
                    "right_context_samples": len(right),
                    "right_context_consumed_sample": item.consumed_sample,
                    "right_context_waited_samples": 0,
                    "owned_read": base,
                    "right_read": alternative,
                    "right_selected": bool(use_right),
                    "right_decode_ms": right_ms,
                }
                if use_right:
                    base = alternative
        return base, {"status": "recovered" if base else "no_timed_speech", **fields}

    async def _finalize_asr_result(
        self,
        loop: asyncio.AbstractEventLoop,
        item: _PendingAudio,
        text: str,
        span: dict,
        *,
        gpu_lock=None,
        prev_last_tok_sample: int = 0,
        prev_ja: str = "",
        speculative_hit: bool = False,
    ) -> str:
        raw_text = text
        guard_action = "none"
        primary_fields = None
        verification = None
        meta = getattr(self.backend.recognizer, "last_decode_meta", None)
        bgm_filtered = meta.get("bgm_filtered") if isinstance(meta, dict) else None
        if (item.verify_owned_speech and not text and not bgm_filtered
                and isinstance(meta, dict) and meta.get("backend") == "ane"):
            primary_fields = self._asr_trace_fields()
            started = time.monotonic()
            self.asr_work = loop.run_in_executor(
                self.backend.asr_pool, self._decode_owned_speech, item, gpu_lock
            )
            text, verification = await asyncio.shield(self.asr_work)
            if self.cancelled.is_set():
                return ""
            verification["elapsed_ms"] = round((time.monotonic() - started) * 1000, 2)
            guard_action = "owned_audio_recovered" if text else "owned_audio_empty"
        elif item.best_draft_ja and not bgm_filtered:
            draft_norm = _NON_SPEECH_STRIP.sub("", item.best_draft_ja)
            final_norm = _NON_SPEECH_STRIP.sub("", text)
            threshold = max(4, int(len(draft_norm) * 0.55))
            if len(draft_norm) >= 6 and len(final_norm) < threshold:
                if self.backend.uses_speech_cpp_asr:
                    retry_beam = lambda s=item, pt=prev_last_tok_sample, pj=prev_ja: _call_with_cancel(
                        self.backend.recognizer.decode,
                        s.samples,
                        cancel_event=self.cancelled,
                        start_sample=s.start_sample,
                        dedup_before_sample=s.dedup_before_sample,
                        prev_last_tok_sample=pt,
                        prev_ja=pj,
                        decoding_override="beam",
                        gpu_lock=gpu_lock,
                    )
                    self.asr_work = loop.run_in_executor(
                        self.backend.asr_pool,
                        lambda fn=retry_beam, t=text, it=item: _guard_final_against_draft(
                            t, it, retry_beam_fn=fn
                        ),
                    )
                    text, guard_action = await asyncio.shield(self.asr_work)
                    if self.cancelled.is_set():
                        return ""
                    retry_meta = getattr(self.backend.recognizer, "last_decode_meta", None)
                    retry_bgm = retry_meta.get("bgm_filtered") if isinstance(retry_meta, dict) else None
                    if retry_bgm and guard_action in ("fallback_draft", "merged_draft_tail"):
                        text = ""
                        guard_action = "none"
                        bgm_filtered = retry_bgm
                else:
                    text, guard_action = _guard_final_against_draft(text, item)
                if guard_action in ("fallback_draft", "merged_draft_tail") and self.backend.uses_speech_cpp_asr:
                    rec = self.backend.recognizer
                    get_gate = getattr(rec, "_get_speech_gate", None)
                    gate = get_gate() if callable(get_gate) else getattr(rec, "_speech_gate", None)
                    owned = _slice_owned_pcm(
                        item.samples,
                        start_sample=item.start_sample,
                        dedup_before_sample=item.dedup_before_sample,
                    )
                    if (
                        gate is not None
                        and len(owned) / float(RATE) >= BGM_GATE_MIN_AUDIO_S
                        and not gate.has_speech(owned)
                    ):
                        text = ""
                        guard_action = "none"
                        bgm_filtered = "bgm_low_speech_prob"
        dup_stripped: str | None = None
        if self._right_replace_anchor is not None and item.dedup_before_sample == self._right_replace_anchor[0] and text:
            cur_meta = getattr(self.backend.recognizer, "last_decode_meta", None)
            first_tok = int(cur_meta.get("first_token_sample", 0) or 0) if isinstance(cur_meta, dict) else 0
            stripped, did_strip = strip_cross_boundary_dup_char(
                text,
                dup_char=self._right_replace_anchor[2],
                first_token_sample=first_tok,
                boundary_sample=self._right_replace_anchor[0],
                prev_token_sample=self._right_replace_anchor[1],
            )
            if did_strip:
                text = stripped
                dup_stripped = self._right_replace_anchor[2]
        isolated_tail = _is_isolated_single_char_tail(
            text,
            cut_reason=item.cut_reason,
            dedup_before_sample=item.dedup_before_sample,
        )
        if isolated_tail:
            text = ""
        meaningful = _has_meaningful_ja(text)
        extra = primary_fields if primary_fields is not None else self._asr_trace_fields()
        if speculative_hit:
            extra["speculative_hit"] = True
        if dup_stripped is not None:
            extra["right_boundary_dup_stripped"] = dup_stripped
        if verification is not None:
            extra["owned_audio_verification"] = verification
        if guard_action != "none":
            extra["draft_guard"] = guard_action
        if isolated_tail:
            extra["mt_skipped"] = "isolated_tail"
        elif bgm_filtered and not text:
            extra["bgm_filtered"] = str(bgm_filtered)
            extra["mt_skipped"] = str(bgm_filtered)
        elif text and not meaningful:
            extra["mt_skipped"] = "punct_only"
        # A second window can emit the last word a frame later. Keep its text
        # for deduplication, but preserve the primary empty result's time slack
        # so the next window can still recover the start of the following word.
        self._commit_asr_watermark(
            item,
            text,
            primary_timing=verification is None,
            verification=verification,
        )
        if self.record:
            self.record("asr_end", text_ja=text, raw_text_ja=raw_text, **span, **extra)
        return text if meaningful else ""

    def _identify_speaker(self, item: _PendingAudio) -> str | None:
        tracker = self._speaker_tracker
        if tracker is None or self.cancelled.is_set():
            return None
        try:
            owned = _slice_owned_pcm(
                item.samples,
                start_sample=item.start_sample,
                dedup_before_sample=item.dedup_before_sample,
            )
            return tracker.identify(
                owned,
                start_sample=max(item.start_sample, item.dedup_before_sample),
                end_sample=item.end_sample,
            )
        except Exception as exc:
            log.warning("speaker_identify_failed: %s", exc)
            return None

    def _format_mt_input(self, text_ja: str, *, speaker: str | None = None) -> str:
        return format_mt_source_ja(
            text_ja,
            speaker=speaker,
            pass_speaker=self._pass_speaker,
            glossary=self._glossary,
        )

    def translate(self, segment, loop: asyncio.AbstractEventLoop | None = None):
        self._last_mt_drop_reason = None
        mt_text = self._format_mt_input(segment.text_ja, speaker=getattr(segment, "speaker", None))
        if self.record:
            self.record("mt_start", **vars(segment))
        on_delta = None
        if loop is not None:
            on_delta = lambda partial: None if self.cancelled.is_set() else loop.call_soon_threadsafe(
                self._schedule_delta, segment, partial
            )
        supports_deferred = callable(getattr(self.backend.translator, "commit_pending", None))
        gpu_lock = getattr(self.backend, "_gpu_fallback_lock", None) if self._use_ane_parallel else None
        with (gpu_lock if gpu_lock is not None else nullcontext()):
            if supports_deferred:
                text = _call_with_cancel(
                    self.backend.translator.translate,
                    self.translation,
                    mt_text,
                    cancel_event=self.cancelled,
                    start_sample=segment.start_sample,
                    end_sample=segment.end_sample,
                    on_delta=on_delta,
                    auto_commit=False,
                )
            else:
                text = _call_with_cancel(
                    self.backend.translator.translate,
                    self.translation,
                    mt_text,
                    cancel_event=self.cancelled,
                    start_sample=segment.start_sample,
                    end_sample=segment.end_sample,
                    on_delta=on_delta,
                )
        mt_meta = getattr(self.backend.translator, "last_translate_meta", None)
        is_invalid = isinstance(mt_meta, dict) and (
            mt_meta.get("stop_reason") in ("length_limit", "cancelled", "error")
            or mt_meta.get("valid") is False
        )
        if self.record:
            extra = (
                {
                    k: mt_meta[k]
                    for k in ("stop_reason", "reused_tokens", "fed_tokens", "gen_tokens", "valid", "reject_reason")
                    if k in mt_meta
                }
                if isinstance(mt_meta, dict)
                else {}
            )
            if is_invalid:
                extra["dropped_reason"] = str(
                    mt_meta.get("reject_reason") or mt_meta.get("stop_reason") or "invalid"
                )
            self.record("mt_end", text_zh=text, **vars(segment), **extra)
        if is_invalid:
            if isinstance(mt_meta, dict) and mt_meta.get("kana_leak"):
                self._last_mt_drop_reason = "kana_leak"
            elif isinstance(mt_meta, dict) and mt_meta.get("reject_reason"):
                self._last_mt_drop_reason = str(mt_meta["reject_reason"])
            elif isinstance(mt_meta, dict) and not text and mt_meta.get("stop_reason") == "eos":
                self._last_mt_drop_reason = "empty"
            else:
                self._last_mt_drop_reason = str(mt_meta.get("stop_reason") or "invalid")
            return ""
        if not text:
            self._last_mt_drop_reason = "empty"
        return text

    async def run_translation(self):
        try:
            loop = asyncio.get_running_loop()
            while (segment := await self.pending.get()) is not None:
                if self.cancelled.is_set():
                    break
                self.mt_work = loop.run_in_executor(self.backend.mt_pool, self.translate, segment, loop)
                translated = await asyncio.shield(self.mt_work)
                await self._drain_deltas()
                await self._emit_mt_result(segment, translated)
        except Exception:
            if not self.cancelled.is_set():
                await self.emit(BackendError())

    async def _run_cpp_asr(self):
        try:
            loop = asyncio.get_running_loop()
            while (item := await self._cpp_asr_queue.get()) is not None:
                if self.cancelled.is_set():
                    break
                span = {"segment_id": item.segment_id, "start_sample": item.start_sample, "end_sample": item.end_sample}
                if self.record:
                    self.record("asr_start", **span)
                prev_tok, prev_ja = self._prepare_asr_watermark(item.dedup_before_sample)
                self.asr_work = loop.run_in_executor(
                    self.backend.asr_pool,
                    lambda s=item, pt=prev_tok, pj=prev_ja: _call_with_cancel(
                        self.backend.recognizer.decode,
                        s.samples,
                        cancel_event=self.cancelled,
                        start_sample=s.start_sample,
                        dedup_before_sample=s.dedup_before_sample,
                        prev_last_tok_sample=pt,
                        prev_ja=pj,
                    ),
                )
                text = await asyncio.shield(self.asr_work)
                if self.cancelled.is_set():
                    break
                raw_text = text
                isolated_tail = _is_isolated_single_char_tail(
                    text,
                    cut_reason=item.cut_reason,
                    dedup_before_sample=item.dedup_before_sample,
                )
                if isolated_tail:
                    text = ""
                meaningful = _has_meaningful_ja(text)
                self._commit_asr_watermark(item, text)
                if self.record:
                    extra = self._asr_trace_fields()
                    bgm_filtered = extra.get("bgm_filtered")
                    if isolated_tail:
                        extra["mt_skipped"] = "isolated_tail"
                    elif bgm_filtered and not text:
                        extra["mt_skipped"] = str(bgm_filtered)
                    elif text and not meaningful:
                        extra["mt_skipped"] = "punct_only"
                    self.record("asr_end", text_ja=text, raw_text_ja=raw_text, **span, **extra)
                if meaningful:
                    speaker = (
                        await loop.run_in_executor(self.backend.asr_pool, self._identify_speaker, item)
                        if self._speaker_tracker is not None
                        else None
                    )
                    if self.cancelled.is_set():
                        break
                    self._enqueue_segment(
                        RecognizedSegment(item.segment_id, item.start_sample, item.end_sample, text, speaker)
                    )
            await self.pending.put(None)
        except Exception as exc:
            if not self.cancelled.is_set():
                await self.emit(exc if isinstance(exc, BackendError) else BackendError())

    async def _run_ane_asr(self):
        """Dedicated ANE ASR worker: Final ASR > Draft ASR, feeding GPU MT queue in parallel."""
        try:
            loop = asyncio.get_running_loop()
            gpu_lock = getattr(self.backend, "_gpu_fallback_lock", None)
            while not self.cancelled.is_set():
                if not getattr(self.backend, "ane_runtime_active", True) and self._mt_queue:
                    await self._ane_mt_idle.wait()
                    continue
                if self._asr_queue:
                    item = self._asr_queue.popleft()
                    self._queued_audio_s = max(0.0, self._queued_audio_s - len(item.samples) / RATE)
                    span = {"segment_id": item.segment_id, "start_sample": item.start_sample, "end_sample": item.end_sample}
                    if self.record:
                        self.record("asr_start", **span)
                    prev_tok, prev_ja = self._prepare_asr_watermark(item.dedup_before_sample)
                    spec_hit = self._consume_spec_result(item, prev_tok, prev_ja)
                    if spec_hit is not None:
                        self.backend.recognizer.last_decode_meta = dict(spec_hit.decode_meta)
                        ane_obj = getattr(self.backend.recognizer, "_ane", None)
                        if ane_obj is not None:
                            ane_obj.last_timed_tokens = spec_hit.timed_tokens
                        text = spec_hit.text
                    else:
                        self.asr_work = loop.run_in_executor(
                            self.backend.asr_pool,
                            lambda s=item, pt=prev_tok, pj=prev_ja: _call_with_cancel(
                                self.backend.recognizer.decode,
                                s.samples,
                                cancel_event=self.cancelled,
                                start_sample=s.start_sample,
                                dedup_before_sample=s.dedup_before_sample,
                                prev_last_tok_sample=pt,
                                prev_ja=pj,
                                gpu_lock=gpu_lock,
                            ),
                        )
                        text = await asyncio.shield(self.asr_work)
                    if self.cancelled.is_set():
                        break
                    text = await self._finalize_asr_result(
                        loop,
                        item,
                        text,
                        span,
                        gpu_lock=gpu_lock,
                        prev_last_tok_sample=prev_tok,
                        prev_ja=prev_ja,
                        speculative_hit=spec_hit is not None,
                    )
                    if self.cancelled.is_set():
                        break
                    if text:
                        speaker = (
                            await loop.run_in_executor(self.backend.asr_pool, self._identify_speaker, item)
                            if self._speaker_tracker is not None
                            else None
                        )
                        if self.cancelled.is_set():
                            break
                        seg = RecognizedSegment(item.segment_id, item.start_sample, item.end_sample, text, speaker)
                        self._preview_emitted = False
                        self._cancel_active_refiner()
                        self._mt_queue.append(seg)
                        self._enqueue_refiner_segment(item, text)
                        self._ane_mt_idle.clear()
                        if self.record:
                            self.record("mt_enqueued", **vars(seg))
                        self._ane_mt_ready.set()
                    elif self._preview_emitted:
                        self._preview_emitted = False
                        await self.emit(CaptionDiscard(item.start_sample, item.end_sample, "asr_empty", item.segment_id))
                    continue
                if self._pending_spec is not None:
                    spec = self._pending_spec
                    self._pending_spec = None
                    if self.cancelled.is_set() or not getattr(self.backend, "ane_runtime_active", True):
                        continue
                    spec_gen, spec_cancel = self._begin_spec_token()
                    self._inflight_spec = (spec, spec_gen, spec_cancel)
                    spec_prev_tok = self._last_asr_tok_sample if spec.dedup_before_sample > 0 else 0
                    spec_prev_ja = self._last_ja if spec.dedup_before_sample > 0 else ""

                    def _run_spec(s=spec, ev=spec_cancel, pt=spec_prev_tok, pj=spec_prev_ja):
                        text_out = _call_with_cancel(
                            self.backend.recognizer.decode,
                            s.samples,
                            cancel_event=ev,
                            start_sample=s.start_sample,
                            dedup_before_sample=s.dedup_before_sample,
                            prev_last_tok_sample=pt,
                            prev_ja=pj,
                            gpu_lock=gpu_lock,
                        )
                        meta_raw = getattr(self.backend.recognizer, "last_decode_meta", None)
                        meta_copy = dict(meta_raw) if isinstance(meta_raw, dict) else {}
                        ane_obj = getattr(self.backend.recognizer, "_ane", None)
                        timed_toks = tuple(getattr(ane_obj, "last_timed_tokens", ())) if ane_obj is not None else ()
                        return text_out, meta_copy, timed_toks

                    try:
                        self.asr_work = loop.run_in_executor(self.backend.asr_pool, _run_spec)
                        spec_text, spec_meta, spec_toks = await asyncio.shield(self.asr_work)
                    finally:
                        if self._inflight_spec is not None and self._inflight_spec[1] == spec_gen:
                            self._inflight_spec = None
                    if not self.cancelled.is_set() and not spec_cancel.is_set() and spec_gen == self._spec_gen:
                        self._spec_result = _SpeculativeAsrResult(
                            start_sample=spec.start_sample,
                            end_sample=spec.start_sample + len(spec.samples),
                            dedup_before_sample=spec.dedup_before_sample,
                            samples=spec.samples,
                            prev_last_tok_sample=spec_prev_tok,
                            prev_ja=spec_prev_ja,
                            text=spec_text,
                            decode_meta=spec_meta,
                            timed_tokens=spec_toks,
                        )
                    continue
                if self._pending_draft is not None:
                    snap = self._pending_draft
                    self._pending_draft = None
                    if self.cancelled.is_set():
                        break
                    draft_gen, draft_cancel = self._begin_draft_token()
                    draft_prev_tok = self._last_asr_tok_sample if snap.dedup_before_sample > 0 else 0
                    draft_prev_ja = self._last_ja if snap.dedup_before_sample > 0 else ""
                    self.asr_work = loop.run_in_executor(
                        self.backend.asr_pool,
                        lambda s=snap, ev=draft_cancel, pt=draft_prev_tok, pj=draft_prev_ja: _call_with_cancel(
                            self.backend.recognizer.decode,
                            s.samples,
                            cancel_event=ev,
                            start_sample=s.start_sample,
                            dedup_before_sample=s.dedup_before_sample,
                            prev_last_tok_sample=pt,
                            prev_ja=pj,
                            decoding_override="greedy",
                            pad_ms_override=350,
                            gpu_lock=gpu_lock,
                        ),
                    )
                    draft_ja = await asyncio.shield(self.asr_work)
                    if (
                        not self.cancelled.is_set()
                        and not draft_cancel.is_set()
                        and draft_gen == self._draft_gen
                        and snap.end_sample > self._last_final_end_sample
                        and not self._asr_queue
                        and not self._mt_queue
                        and draft_ja
                    ):
                        self._record_draft_candidate(snap, draft_ja)
                        if _should_emit_draft_ja(self._last_draft_ja, draft_ja):
                            self._cancel_active_refiner()
                            self._pending_draft_ja = (snap, draft_ja, draft_gen, draft_cancel)
                            self._ane_mt_ready.set()
                    continue
                if self._asr_input_done:
                    break
                self._ane_asr_ready.clear()
                await self._ane_asr_ready.wait()
            self._mt_input_done = True
            self._ane_mt_ready.set()
        except Exception as exc:
            self._mt_input_done = True
            self._ane_mt_ready.set()
            if not self.cancelled.is_set():
                await self.emit(exc if isinstance(exc, BackendError) else BackendError())

    async def _run_ane_mt_scheduler(self):
        """Dedicated GPU MT worker running in parallel with ANE ASR: Final MT > Draft MT."""
        try:
            loop = asyncio.get_running_loop()
            gpu_lock = getattr(self.backend, "_gpu_fallback_lock", None)

            def _draft_mt(ja: str, ev: threading.Event, start_s: int):
                with (gpu_lock if gpu_lock is not None else nullcontext()):
                    return _call_with_cancel(
                        self.backend.translator.translate_draft,
                        self.translation,
                        ja,
                        cancel_event=ev,
                        start_sample=start_s,
                    )

            while not self.cancelled.is_set():
                if self._mt_queue:
                    segment = self._mt_queue.popleft()
                    self.mt_work = loop.run_in_executor(self.backend.mt_pool, self.translate, segment, loop)
                    translated = await asyncio.shield(self.mt_work)
                    await self._drain_deltas()
                    await self._emit_mt_result(segment, translated)
                    if not self._mt_queue:
                        self._ane_mt_idle.set()
                    continue
                self._ane_mt_idle.set()
                if self._pending_draft_ja is not None:
                    snap, draft_ja, draft_gen, draft_cancel = self._pending_draft_ja
                    self._pending_draft_ja = None
                    if (
                        self.cancelled.is_set()
                        or draft_cancel.is_set()
                        or draft_gen != self._draft_gen
                        or snap.end_sample <= self._last_final_end_sample
                        or self._asr_queue
                        or self._mt_queue
                    ):
                        continue
                    draft_speaker = (
                        self._speaker_tracker.continuous_speaker(snap.start_sample)
                        if self._speaker_tracker is not None
                        else None
                    )
                    draft_input_ja = self._format_mt_input(draft_ja, speaker=draft_speaker)
                    self.mt_work = loop.run_in_executor(
                        self.backend.mt_pool, _draft_mt, draft_input_ja, draft_cancel, snap.start_sample
                    )
                    draft_zh = await asyncio.shield(self.mt_work)
                    if (
                        not self.cancelled.is_set()
                        and not draft_cancel.is_set()
                        and draft_gen == self._draft_gen
                        and snap.end_sample > self._last_final_end_sample
                        and not self._asr_queue
                        and not self._mt_queue
                        and draft_zh
                    ):
                        self._last_draft_ja = draft_ja
                        self._preview_emitted = True
                        self._preview_span = (snap.start_sample, snap.end_sample)
                        if self.record:
                            self.record(
                                "draft_sent",
                                start_sample=snap.start_sample,
                                end_sample=snap.end_sample,
                                text_ja=draft_ja,
                                text_zh=draft_zh,
                            )
                        await self.emit(
                            CaptionDelta(snap.start_sample, snap.end_sample, draft_zh, kind="preview")
                        )
                    continue
                if (
                    self._pending_refiner is None
                    and self._mt_input_done
                    and not self._refiner_final_flushed
                    and self._refiner_accum is not None
                    and not self._asr_queue
                    and not self._mt_queue
                ):
                    self._refiner_final_flushed = True
                    tail_win = self._refiner_accum.pop_ready(force=True)
                    if tail_win is not None:
                        self._pending_refiner = tail_win
                if (
                    self._pending_refiner is not None
                    and not self._mt_queue
                    and not self._asr_queue
                    and self._pending_draft_ja is None
                    and not self.cancelled.is_set()
                ):
                    win = self._pending_refiner
                    self._pending_refiner = None
                    await self._run_refiner_window(loop, win, gpu_lock)
                    continue
                if self._mt_input_done:
                    if not self.cancelled.is_set() and self._preview_emitted:
                        self._preview_emitted = False
                        await self.emit(CaptionDiscard(*self._preview_span, "session_finished"))
                    break
                self._ane_mt_ready.clear()
                await self._ane_mt_ready.wait()
        except Exception:
            if not self.cancelled.is_set():
                await self.emit(BackendError())
        finally:
            self._ane_mt_idle.set()

    async def _run_mlx_scheduler(self):
        """Single-MLX-thread priority scheduler: MT > ASR."""
        try:
            loop = asyncio.get_running_loop()
            while not self.cancelled.is_set():
                if self._mt_queue:
                    segment = self._mt_queue.popleft()
                    self.mt_work = loop.run_in_executor(self.backend.mt_pool, self.translate, segment, loop)
                    translated = await asyncio.shield(self.mt_work)
                    await self._drain_deltas()
                    await self._emit_mt_result(segment, translated)
                    continue
                if self._asr_queue:
                    item = self._asr_queue.popleft()
                    self._queued_audio_s = max(0.0, self._queued_audio_s - len(item.samples) / RATE)
                    span = {"segment_id": item.segment_id, "start_sample": item.start_sample, "end_sample": item.end_sample}
                    if self.record:
                        self.record("asr_start", **span)
                    prev_tok, prev_ja = (
                        self._prepare_asr_watermark(item.dedup_before_sample)
                        if self.backend.uses_speech_cpp_asr
                        else (0, "")
                    )
                    if self.backend.uses_speech_cpp_asr:
                        self.asr_work = loop.run_in_executor(
                            self.backend.asr_pool,
                            lambda s=item, pt=prev_tok, pj=prev_ja: _call_with_cancel(
                                self.backend.recognizer.decode,
                                s.samples,
                                cancel_event=self.cancelled,
                                start_sample=s.start_sample,
                                dedup_before_sample=s.dedup_before_sample,
                                prev_last_tok_sample=pt,
                                prev_ja=pj,
                            ),
                        )
                    else:
                        self.asr_work = loop.run_in_executor(
                            self.backend.mt_pool,
                            lambda s=item.samples: _call_with_cancel(
                                self.backend.recognizer.decode, s, cancel_event=self.cancelled
                            ),
                        )
                    text = await asyncio.shield(self.asr_work)
                    if self.cancelled.is_set():
                        break
                    if not self.backend.uses_speech_cpp_asr and item.has_overlap and self._last_ja and text:
                        text = _dedup_boundary_ja(self._last_ja, text)
                    text = await self._finalize_asr_result(
                        loop,
                        item,
                        text,
                        span,
                        prev_last_tok_sample=prev_tok,
                        prev_ja=prev_ja,
                    )
                    if self.cancelled.is_set():
                        break
                    if text:
                        speaker = (
                            await loop.run_in_executor(self.backend.asr_pool, self._identify_speaker, item)
                            if self._speaker_tracker is not None
                            else None
                        )
                        if self.cancelled.is_set():
                            break
                        seg = RecognizedSegment(item.segment_id, item.start_sample, item.end_sample, text, speaker)
                        self._preview_emitted = False
                        self._cancel_active_refiner()
                        self._mt_queue.append(seg)
                        self._enqueue_refiner_segment(item, text)
                        if self.record:
                            self.record("mt_enqueued", **vars(seg))
                    elif self._preview_emitted:
                        self._preview_emitted = False
                        await self.emit(CaptionDiscard(item.start_sample, item.end_sample, "asr_empty", item.segment_id))
                    continue
                if self._pending_draft is not None:
                    snap = self._pending_draft
                    self._pending_draft = None
                    if self.cancelled.is_set():
                        break
                    draft_gen, draft_cancel = self._begin_draft_token()
                    draft_prev_tok = self._last_asr_tok_sample if snap.dedup_before_sample > 0 else 0
                    draft_prev_ja = self._last_ja if snap.dedup_before_sample > 0 else ""
                    self.asr_work = loop.run_in_executor(
                        self.backend.asr_pool,
                        lambda s=snap, ev=draft_cancel, pt=draft_prev_tok, pj=draft_prev_ja: _call_with_cancel(
                            self.backend.recognizer.decode,
                            s.samples,
                            cancel_event=ev,
                            start_sample=s.start_sample,
                            dedup_before_sample=s.dedup_before_sample,
                            prev_last_tok_sample=pt,
                            prev_ja=pj,
                            decoding_override="greedy",
                            pad_ms_override=350,
                        ),
                    )
                    draft_ja = await asyncio.shield(self.asr_work)
                    if (
                        self.cancelled.is_set()
                        or draft_cancel.is_set()
                        or draft_gen != self._draft_gen
                        or snap.end_sample <= self._last_final_end_sample
                        or self._asr_queue
                        or self._mt_queue
                        or not draft_ja
                    ):
                        continue
                    self._record_draft_candidate(snap, draft_ja)
                    if not _should_emit_draft_ja(self._last_draft_ja, draft_ja):
                        continue
                    draft_speaker = (
                        self._speaker_tracker.continuous_speaker(snap.start_sample)
                        if self._speaker_tracker is not None
                        else None
                    )
                    draft_input_ja = self._format_mt_input(draft_ja, speaker=draft_speaker)
                    self.mt_work = loop.run_in_executor(
                        self.backend.mt_pool,
                        lambda ja=draft_input_ja, ev=draft_cancel, st_s=snap.start_sample: _call_with_cancel(
                            self.backend.translator.translate_draft,
                            self.translation,
                            ja,
                            cancel_event=ev,
                            start_sample=st_s,
                        ),
                    )
                    draft_zh = await asyncio.shield(self.mt_work)
                    if (
                        not self.cancelled.is_set()
                        and not draft_cancel.is_set()
                        and draft_gen == self._draft_gen
                        and snap.end_sample > self._last_final_end_sample
                        and not self._asr_queue
                        and not self._mt_queue
                        and draft_zh
                    ):
                        self._last_draft_ja = draft_ja
                        self._preview_emitted = True
                        self._preview_span = (snap.start_sample, snap.end_sample)
                        if self.record:
                            self.record(
                                "draft_sent",
                                start_sample=snap.start_sample,
                                end_sample=snap.end_sample,
                                text_ja=draft_ja,
                                text_zh=draft_zh,
                            )
                        await self.emit(
                            CaptionDelta(snap.start_sample, snap.end_sample, draft_zh, kind="preview")
                        )
                    continue
                if (
                    self._pending_refiner is None
                    and self._input_done
                    and not self._refiner_final_flushed
                    and self._refiner_accum is not None
                    and not self._asr_queue
                    and not self._mt_queue
                ):
                    self._refiner_final_flushed = True
                    tail_win = self._refiner_accum.pop_ready(force=True)
                    if tail_win is not None:
                        self._pending_refiner = tail_win
                if (
                    self._pending_refiner is not None
                    and not self._mt_queue
                    and not self._asr_queue
                    and not self.cancelled.is_set()
                ):
                    win = self._pending_refiner
                    self._pending_refiner = None
                    await self._run_refiner_window(loop, win, None)
                    continue
                if self._input_done:
                    if not self.cancelled.is_set() and self._preview_emitted:
                        self._preview_emitted = False
                        await self.emit(CaptionDiscard(*self._preview_span, "session_finished"))
                    break
                self._work_ready.clear()
                await self._work_ready.wait()
        except Exception:
            if not self.cancelled.is_set():
                await self.emit(BackendError())

    def _enqueue_segment(self, segment):
        try:
            self.pending.put_nowait(segment)
            if self.record:
                self.record("mt_enqueued", **vars(segment))
        except asyncio.QueueFull:
            raise BackendError("overloaded") from None

    async def accept_pcm(self, frame):
        loop = asyncio.get_running_loop()
        if not self.backend.uses_mlx_asr and not self.backend.uses_speech_cpp_asr:
            self.asr_work = loop.run_in_executor(
                self.backend.asr_pool, self.backend.recognizer.segments, self.vad, frame,
                self.segment_ids, self.record)
            for segment in await asyncio.shield(self.asr_work):
                self._enqueue_segment(segment)
            return

        vad_pool = self.backend.vad_pool if self.backend.uses_speech_cpp_asr else self.backend.asr_pool
        want_spec = (
            self._use_ane_parallel
            and self.backend.uses_speech_cpp_asr
            and getattr(self.segmenter, "max_segment_samples", 0) > 0
            and frame is not None
            and len(frame) >= 2
        )
        spec_chunk: _EmittedChunk | None = None
        if (self._use_gpu_serial or self._use_ane_parallel) and self.backend.uses_speech_cpp_asr and self._draft_interval_s > 0:
            def _push_preview_and_peek():
                rel, sn = self.segmenter.push_and_preview(frame, draft_interval_s=self._draft_interval_s)
                sp = self.segmenter.peek_prospective_valley_cut(len(frame) // 2) if (want_spec and not rel) else None
                return rel, sn, sp
            released, snap, spec_chunk = await loop.run_in_executor(vad_pool, _push_preview_and_peek)
        elif want_spec:
            def _push_and_peek():
                rel = self.segmenter.push(frame)
                sp = self.segmenter.peek_prospective_valley_cut(len(frame) // 2) if not rel else None
                return rel, sp
            released, spec_chunk = await loop.run_in_executor(vad_pool, _push_and_peek)
            snap = None
        else:
            released = await loop.run_in_executor(vad_pool, self.segmenter.push, frame)
            snap = None

        best_draft: _DraftHypothesis | None = None
        if self._use_gpu_serial or self._use_ane_parallel:
            if released:
                best_draft = self._active_draft_best
                self._cancel_active_draft()
                if self._use_ane_parallel:
                    first = released[0]
                    first_end = first.start_sample + len(first.samples)
                    keep_spec = False
                    if first.cut_reason == "energy_valley":
                        if self._inflight_spec is not None:
                            sp, _sg, _sev = self._inflight_spec
                            keep_spec = self._spec_matches(
                                first.start_sample, first_end, first.dedup_before_sample, first.samples,
                                sp.start_sample, sp.start_sample + len(sp.samples), sp.dedup_before_sample, sp.samples,
                            )
                        elif self._spec_result is not None:
                            sr = self._spec_result
                            keep_spec = self._spec_matches(
                                first.start_sample, first_end, first.dedup_before_sample, first.samples,
                                sr.start_sample, sr.end_sample, sr.dedup_before_sample, sr.samples,
                            )
                    if keep_spec:
                        self._pending_spec = None
                    else:
                        self._cancel_speculative()
                for chunk in released:
                    self._last_final_end_sample = max(
                        self._last_final_end_sample, chunk.start_sample + len(chunk.samples)
                    )
                self._pending_draft = None
                if self._use_ane_parallel:
                    self._pending_draft_ja = None
                self._last_draft_ja = ""
                self._active_draft_best = None
            elif (
                self._use_ane_parallel
                and spec_chunk is not None
                and not self._asr_queue
                and getattr(self.backend, "ane_runtime_active", True)
            ):
                sp_end = spec_chunk.start_sample + len(spec_chunk.samples)
                already_running = False
                if self._inflight_spec is not None:
                    sp, _sg, _sev = self._inflight_spec
                    already_running = self._spec_matches(
                        spec_chunk.start_sample, sp_end, spec_chunk.dedup_before_sample, spec_chunk.samples,
                        sp.start_sample, sp.start_sample + len(sp.samples), sp.dedup_before_sample, sp.samples,
                    )
                already_done = False
                if self._spec_result is not None:
                    sr = self._spec_result
                    already_done = self._spec_matches(
                        spec_chunk.start_sample, sp_end, spec_chunk.dedup_before_sample, spec_chunk.samples,
                        sr.start_sample, sr.end_sample, sr.dedup_before_sample, sr.samples,
                    )
                if not already_running and not already_done:
                    self._pending_spec = spec_chunk
                    self._ane_asr_ready.set()
            else:
                if (
                    self._use_ane_parallel
                    and spec_chunk is None
                    and (self._pending_spec is not None or self._inflight_spec is not None or self._spec_result is not None)
                ):
                    self._cancel_speculative()
                if snap is not None and not self._asr_queue and not self._mt_queue:
                    self._cancel_active_refiner()
                    self._pending_draft = snap
                    (self._ane_asr_ready if self._use_ane_parallel else self._work_ready).set()

        for idx, chunk in enumerate(released):
            segment_id = next(self.segment_ids)
            start = chunk.start_sample
            samples = chunk.samples
            end = start + len(samples)
            attach_draft = (
                idx == 0
                and best_draft is not None
                and chunk.dedup_before_sample == 0
                and abs(start - best_draft.start_sample) <= int(0.8 * RATE)
            )
            verify_owned = (
                getattr(self.backend.profile.asr, "verify_empty_overlap", False)
                and idx == 0
                and start < chunk.dedup_before_sample < end
                and (
                    (not self._preview_emitted and chunk.cut_reason == "energy_valley")
                    or (
                        self._preview_emitted and best_draft is not None
                        and best_draft.owned_boundary == chunk.dedup_before_sample
                        and self._preview_span == (start, best_draft.end_sample)
                        and best_draft.start_sample == start
                        and chunk.dedup_before_sample < best_draft.end_sample <= end
                    )
                )
            )
            if self.record:
                self.record(
                    "vad_released",
                    segment_id=segment_id,
                    start_sample=start,
                    end_sample=end,
                    cut_reason=chunk.cut_reason,
                    dedup_before_sample=chunk.dedup_before_sample,
                )
            item = _PendingAudio(
                segment_id,
                start,
                end,
                samples,
                chunk.dedup_before_sample > 0,
                chunk.dedup_before_sample,
                best_draft.text_ja if attach_draft else "",
                best_draft.end_sample if attach_draft else 0,
                chunk.cut_reason,
                verify_owned,
                chunk.right_pcm if verify_owned else None,
                chunk.consumed_sample,
            )
            if self._use_gpu_serial or self._use_ane_parallel:
                dur = len(samples) / RATE
                if self._queued_audio_s + dur > self.MAX_QUEUED_AUDIO_S:
                    raise BackendError("overloaded")
                self._asr_queue.append(item)
                self._queued_audio_s += dur
                self._cancel_active_refiner()
                (self._ane_asr_ready if self._use_ane_parallel else self._work_ready).set()
            else:
                try:
                    self._cpp_asr_queue.put_nowait(item)
                except asyncio.QueueFull:
                    raise BackendError("overloaded") from None

    async def finish(self):
        self._cancel_active_draft()
        self._cancel_speculative()
        self._pending_draft = None
        await self.accept_pcm(None)
        if self._use_gpu_serial:
            self._input_done = True
            self._work_ready.set()
            await asyncio.shield(self.mt_task)
        elif self._use_ane_parallel:
            self._pending_draft_ja = None
            self._asr_input_done = True
            self._ane_asr_ready.set()
            await asyncio.shield(self._cpp_asr_task)
            await asyncio.shield(self.mt_task)
        elif self.backend.uses_speech_cpp_asr:
            await self._cpp_asr_queue.put(None)
            await asyncio.shield(self._cpp_asr_task)
            await asyncio.shield(self.mt_task)
        else:
            await self.pending.put(None)
            await asyncio.shield(self.mt_task)

    async def aclose(self):
        if self.closed:
            return
        self.closed = True
        self.cancelled.set()
        self._cancel_active_draft()
        self._cancel_speculative()
        self._cancel_active_refiner()
        self._pending_draft = None
        self._pending_refiner = None
        self._active_draft_best = None
        if self._use_gpu_serial:
            self._work_ready.set()
        if self._use_ane_parallel:
            self._pending_draft_ja = None
            self._ane_asr_ready.set()
            self._ane_mt_ready.set()
            self._ane_mt_idle.set()
        for task in (self._cpp_asr_task, self.mt_task):
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        for work in (self.asr_work, self.mt_work, self._refiner_work):
            if work is not None:
                with suppress(Exception):
                    await asyncio.shield(work)
        for dt in list(self._delta_tasks):
            dt.cancel()
        if self._delta_tasks:
            await asyncio.gather(*list(self._delta_tasks), return_exceptions=True)
        # Close translation session strictly after in-flight mt_work finishes to prevent KV cache races.
        def _cleanup_translation():
            rollback_fn = getattr(self.backend.translator, "rollback_pending", None)
            if callable(rollback_fn):
                rollback_fn()
            self.translation.close()

        mt_pool = getattr(self.backend, "mt_pool", None)
        if mt_pool is not None:
            try:
                await asyncio.get_running_loop().run_in_executor(mt_pool, _cleanup_translation)
            except RuntimeError:
                _cleanup_translation()
        else:
            _cleanup_translation()
