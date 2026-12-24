"""CPU-only WeSpeaker ResNet34-LM bridge, speaker identity tracker, and MT input formatter."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import threading

import numpy as np

RATE = 16000
_WIN = 400
_HOP = 160
_NFFT = 512
_HALF_FFT = _NFFT // 2
_FREQ_BINS = _HALF_FFT + 1
_MEL_BINS = 80
_MIN_FRAMES = 25
_MAX_FRAMES = 3000
_EMB_DIM = 256
_LOG_FLOOR = np.float32(1.1920929e-07)


def _hz_to_mel(hz: float) -> float:
    return 1127.0 * math.log(1.0 + hz / 700.0)


def _build_mel_filterbank() -> np.ndarray:
    lo = _hz_to_mel(20.0)
    step = (_hz_to_mel(8000.0) - lo) / float(_MEL_BINS + 1)
    fb = np.zeros((_MEL_BINS, _FREQ_BINS), dtype=np.float32)
    for b in range(_MEL_BINS):
        left = lo + b * step
        center = left + step
        right = center + step
        for k in range(_HALF_FFT):
            m = _hz_to_mel(float(k) * float(RATE) / float(_NFFT))
            if left < m < right:
                fb[b, k] = np.float32((m - left) / step if m <= center else (right - m) / step)
    return fb


_HAMMING_WIN = np.asarray(
    [0.54 - 0.46 * math.cos(2.0 * math.pi * i / float(_WIN - 1)) for i in range(_WIN)],
    dtype=np.float32,
)
_MEL_FILTERS = _build_mel_filterbank()


def kaldi_fbank_cmn(pcm: np.ndarray) -> np.ndarray | None:
    """Reference Kaldi-style 80-bin log-mel filterbanks with per-bin CMN ([T, 80] float32).

    Matches Voice.swift / engine/native/speaker_coreml.mm. Returns None when shorter than 25 frames.
    """
    audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if audio.size < _WIN:
        return None
    n_frames = 1 + (audio.size - _WIN) // _HOP
    if n_frames < _MIN_FRAMES:
        return None
    n_frames = min(n_frames, _MAX_FRAMES)

    power = np.zeros((_FREQ_BINS, n_frames), dtype=np.float32)
    for t in range(n_frames):
        frame = audio[t * _HOP : t * _HOP + _WIN] * np.float32(32768.0)
        frame = frame - np.float32(np.mean(frame, dtype=np.float64))
        pre = np.empty_like(frame)
        pre[0] = frame[0] * np.float32(0.03)
        pre[1:] = frame[1:] - np.float32(0.97) * frame[:-1]
        win_frame = pre * _HAMMING_WIN
        spec = np.fft.rfft(win_frame, n=_NFFT)
        mag2 = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)
        power[:_HALF_FFT, t] = mag2[:_HALF_FFT]

    fb = _MEL_FILTERS @ power  # [80, T]
    fb = np.log(np.maximum(fb, _LOG_FLOOR))
    mean = np.mean(fb, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    return np.ascontiguousarray((fb - mean).T, dtype=np.float32)


def _l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size != _EMB_DIM or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if not (norm > 0.0) or not math.isfinite(norm):
        return None
    return (arr / np.float32(norm)).astype(np.float32, copy=False)


class WeSpeakerCoreMlBridge:
    """ctypes binding for CPU-only libspeaker_coreml.dylib."""

    DYLIB_NAME = "libspeaker_coreml.dylib"
    MODEL_DIR_NAME = "speaker.mlmodelc"

    @classmethod
    def is_ready(cls, wespeaker_dir: Path) -> bool:
        return (wespeaker_dir / cls.DYLIB_NAME).is_file() and (wespeaker_dir / cls.MODEL_DIR_NAME).is_dir()

    def __init__(self, wespeaker_dir: Path):
        dylib = wespeaker_dir / self.DYLIB_NAME
        model_dir = wespeaker_dir / self.MODEL_DIR_NAME
        lib = ctypes.CDLL(str(dylib))
        self._lib = lib

        lib.speaker_coreml_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.speaker_coreml_create.restype = ctypes.c_void_p
        lib.speaker_coreml_destroy.argtypes = [ctypes.c_void_p]
        lib.speaker_coreml_destroy.restype = None
        lib.speaker_coreml_fbank.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.speaker_coreml_fbank.restype = ctypes.c_int
        lib.speaker_coreml_embed_fbank.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.speaker_coreml_embed_fbank.restype = ctypes.c_int
        lib.speaker_coreml_embed_pcm.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.speaker_coreml_embed_pcm.restype = ctypes.c_int

        err = ctypes.create_string_buffer(512)
        handle = lib.speaker_coreml_create(str(model_dir).encode("utf-8"), err, 512)
        if not handle:
            raise RuntimeError(f"speaker_coreml_create failed: {err.value.decode('utf-8', 'replace')}")
        self._handle = handle

    def fbank(self, pcm: np.ndarray) -> np.ndarray | None:
        if self._handle is None:
            raise RuntimeError("WeSpeakerCoreMlBridge is closed")
        audio = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
        n_frames = ctypes.c_int32(0)
        rc = self._lib.speaker_coreml_fbank(
            self._handle,
            audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if audio.size else None,
            int(audio.size),
            None,
            0,
            ctypes.byref(n_frames),
        )
        if rc == 1:
            return None
        if rc != 0:
            raise RuntimeError(f"speaker_coreml_fbank sizing failed: rc={rc}")
        feats = np.empty((int(n_frames.value), _MEL_BINS), dtype=np.float32)
        rc = self._lib.speaker_coreml_fbank(
            self._handle,
            audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(audio.size),
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n_frames.value),
            ctypes.byref(n_frames),
        )
        if rc != 0:
            raise RuntimeError(f"speaker_coreml_fbank failed: rc={rc}")
        return feats

    def embed_fbank(self, feats: np.ndarray) -> np.ndarray:
        if self._handle is None:
            raise RuntimeError("WeSpeakerCoreMlBridge is closed")
        arr = np.ascontiguousarray(feats, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != _MEL_BINS:
            raise ValueError(f"Expected feats shape [T, {_MEL_BINS}], got {arr.shape}")
        if arr.shape[0] < _MIN_FRAMES:
            raise ValueError(f"Expected at least {_MIN_FRAMES} fbank frames, got {arr.shape[0]}")
        out = np.empty(_EMB_DIM, dtype=np.float32)
        rc = self._lib.speaker_coreml_embed_fbank(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(arr.shape[0]),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"speaker_coreml_embed_fbank failed: rc={rc}")
        return out

    def embed_pcm(self, pcm: np.ndarray) -> np.ndarray | None:
        if self._handle is None:
            raise RuntimeError("WeSpeakerCoreMlBridge is closed")
        audio = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
        if audio.size < _WIN:
            return None
        out = np.empty(_EMB_DIM, dtype=np.float32)
        rc = self._lib.speaker_coreml_embed_pcm(
            self._handle,
            audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(audio.size),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc == 1:
            return None
        if rc != 0:
            raise RuntimeError(f"speaker_coreml_embed_pcm failed: rc={rc}")
        normed = _l2_normalize(out)
        if normed is None:
            raise RuntimeError("speaker_coreml_embed_pcm returned invalid embedding")
        return normed

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.speaker_coreml_destroy(handle)
            self._handle = None


class SpeakerIdentityTracker:
    """Online speaker clustering tracker using Voice.swift thresholds."""

    def __init__(
        self,
        bridge: WeSpeakerCoreMlBridge | None = None,
        *,
        max_speakers: int = 8,
        join_cos: float = 0.60,
        margin: float = 0.15,
        split_cos: float = 0.50,
        loose_cos: float = 0.30,
        sure_s: float = 1.5,
        apart_s: float = 2.2,
        min_embed_s: float = 0.5,
        continue_gap_s: float = 0.4,
        reset_gap_s: float = 60.0,
        max_weight_s: float = 10.0,
    ):
        self._bridge = bridge
        self.max_speakers = max_speakers
        self.join_cos = join_cos
        self.margin = margin
        self.split_cos = split_cos
        self.loose_cos = loose_cos
        self.sure_s = sure_s
        self.apart_s = apart_s
        self.min_embed_s = min_embed_s
        self.continue_gap_s = continue_gap_s
        self.reset_gap_s = reset_gap_s
        self.max_weight_s = max_weight_s
        self._sums: list[np.ndarray] = []
        self._heard: list[float] = []
        self._last_end_sample: int = 0
        self._last_speaker_idx: int | None = None
        self._lock = threading.Lock()

    @property
    def speaker_count(self) -> int:
        with self._lock:
            return len(self._sums)

    @property
    def last_end_sample(self) -> int:
        with self._lock:
            return self._last_end_sample

    @property
    def last_speaker(self) -> str | None:
        with self._lock:
            if self._last_speaker_idx is None:
                return None
            return f"S{self._last_speaker_idx + 1:02d}"

    def continuous_speaker(self, start_sample: int) -> str | None:
        with self._lock:
            if (
                self._last_speaker_idx is not None
                and self._last_end_sample > 0
                and (start_sample - self._last_end_sample) <= int(self.continue_gap_s * RATE)
            ):
                return f"S{self._last_speaker_idx + 1:02d}"
            return None

    def reset(self) -> None:
        with self._lock:
            self._sums.clear()
            self._heard.clear()
            self._last_end_sample = 0
            self._last_speaker_idx = None

    def _similarities(self, vec: np.ndarray) -> list[float]:
        sims: list[float] = []
        for s in self._sums:
            norm = float(np.linalg.norm(s.astype(np.float64)))
            if not (norm > 0.0) or not math.isfinite(norm):
                sims.append(-1.0)
            else:
                sims.append(float(np.dot(vec, s) / norm))
        return sims

    def _update_centroid(self, idx: int, vec: np.ndarray, dur_s: float) -> None:
        w = np.float32(min(max(dur_s, 0.0), self.max_weight_s))
        self._sums[idx] = self._sums[idx] + vec * w
        self._heard[idx] += max(dur_s, 0.0)

    def identify(
        self,
        pcm: np.ndarray | None,
        *,
        start_sample: int,
        end_sample: int,
        duration_s: float | None = None,
        embedding: np.ndarray | None = None,
    ) -> str | None:
        dur_s = (
            float(duration_s)
            if duration_s is not None
            else (
                len(pcm) / float(RATE)
                if pcm is not None
                else max(0.0, (end_sample - start_sample) / float(RATE))
            )
        )
        # Run CPU CoreML embedding outside self._lock so continuous_speaker() never blocks.
        vec: np.ndarray | None = None
        if embedding is not None:
            vec = _l2_normalize(embedding)
        elif self._bridge is not None and pcm is not None and dur_s >= self.min_embed_s:
            vec = self._bridge.embed_pcm(pcm)

        with self._lock:
            if (
                self._last_end_sample > 0
                and (start_sample - self._last_end_sample) > int(self.reset_gap_s * RATE)
            ):
                self._sums.clear()
                self._heard.clear()
                self._last_end_sample = 0
                self._last_speaker_idx = None

            prev_idx = (
                self._last_speaker_idx
                if (
                    self._last_speaker_idx is not None
                    and self._last_end_sample > 0
                    and (start_sample - self._last_end_sample) <= int(self.continue_gap_s * RATE)
                )
                else None
            )

            if vec is None:
                chosen_idx = prev_idx
                self._last_end_sample = max(self._last_end_sample, end_sample)
                self._last_speaker_idx = chosen_idx
                return f"S{chosen_idx + 1:02d}" if chosen_idx is not None else None

            sims = self._similarities(vec)
            best_idx = max(range(len(sims)), key=lambda i: sims[i]) if sims else None
            best_sim = sims[best_idx] if best_idx is not None else -1.0

            chosen_idx = None
            confirmed = False

            if prev_idx is not None and prev_idx < len(sims):
                if best_idx is not None and best_idx != prev_idx and best_sim >= self.join_cos and best_sim > sims[prev_idx] + self.margin:
                    chosen_idx = best_idx
                    confirmed = True
                elif sims[prev_idx] < self.split_cos and self._heard[prev_idx] >= self.sure_s and dur_s >= self.apart_s:
                    if best_idx is not None and best_idx != prev_idx and best_sim >= self.join_cos:
                        chosen_idx = best_idx
                        confirmed = True
                    elif len(self._sums) < self.max_speakers:
                        chosen_idx = len(self._sums)
                        self._sums.append(np.zeros(_EMB_DIM, dtype=np.float32))
                        self._heard.append(0.0)
                        confirmed = True
                    else:
                        chosen_idx = best_idx
                        confirmed = chosen_idx is not None and best_sim >= self.split_cos
                else:
                    chosen_idx = prev_idx
                    # Only update centroid when the utterance actually resembles prev_idx;
                    # do not poison the centroid with a low-similarity voice kept for anti seat-hopping.
                    confirmed = sims[prev_idx] >= self.split_cos
            else:
                if best_idx is not None and best_sim >= self.join_cos:
                    chosen_idx = best_idx
                    confirmed = True
                elif dur_s >= self.sure_s:
                    if len(self._sums) < self.max_speakers:
                        chosen_idx = len(self._sums)
                        self._sums.append(np.zeros(_EMB_DIM, dtype=np.float32))
                        self._heard.append(0.0)
                        confirmed = True
                    else:
                        chosen_idx = best_idx
                        confirmed = chosen_idx is not None and best_sim >= self.split_cos
                else:
                    # Short isolated utterance (< sure_s): never spawn a new speaker slot.
                    if best_idx is not None and best_sim >= self.loose_cos:
                        chosen_idx = best_idx
                    else:
                        chosen_idx = None

            if confirmed and chosen_idx is not None:
                self._update_centroid(chosen_idx, vec, dur_s)

            self._last_end_sample = max(self._last_end_sample, end_sample)
            self._last_speaker_idx = chosen_idx
            return f"S{chosen_idx + 1:02d}" if chosen_idx is not None else None


def format_mt_source_ja(
    text_ja: str,
    *,
    speaker: str | None = None,
    pass_speaker: bool = False,
    glossary: dict[str, str] | None = None,
    max_glossary_hits: int = 3,
) -> str:
    """Format Japanese cue with optional speaker prefix and source-matched glossary tail."""
    if not text_ja:
        return text_ja
    out = f"[{speaker}] {text_ja}" if (pass_speaker and speaker) else text_ja
    if not glossary or max_glossary_hits <= 0:
        return out
    candidates = sorted(
        ((src, dst) for src, dst in glossary.items() if src and src in text_ja),
        key=lambda item: (-len(item[0]), item[0]),
    )
    selected: list[tuple[str, str]] = []
    for src, dst in candidates:
        if any(src in chosen_src for chosen_src, _ in selected):
            continue
        selected.append((src, dst))
        if len(selected) >= max_glossary_hits:
            break
    if not selected:
        return out
    hint = "，".join(f"{src}={dst}" for src, dst in selected)
    return f"{out}\n（术语：{hint}）"
