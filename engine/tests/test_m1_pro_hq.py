"""Unit tests for the m1-pro-hq MLX GPU profile and single-MLX-thread affinity."""

import asyncio
import hashlib
from pathlib import Path
import threading

import numpy as np
import pytest

from subtitle_service import local_pipeline as lp
from subtitle_service.config import load_settings


ROOT = Path(__file__).resolve().parents[2]
REV_A = "a" * 40
REV_B = "b" * 40


def _write_hq_config(tmp_path: Path, *, enabled: bool = True) -> Path:
    cfg = tmp_path / "profiles.toml"
    cfg.write_text(
        f"""
schema_version = 1
default_profile_id = "reazon-hy"
cache_root = "{tmp_path / 'cache'}"

[server]
port = 18765
allowed_origin = "chrome-extension://{'a' * 32}"

[profiles.reazon-hy]
label = "ReazonSpeech"
type = "local_pipeline"
enabled = true

[profiles.reazon-hy.asr]
type = "reazon_sherpa"
model_revision = "{REV_A}"
threads = 2
vad_pause_ms = 600

[profiles.reazon-hy.mt]
type = "hy_mt2_mlx"
model_revision = "{REV_B}"

[profiles.m1-pro-hq]
label = "Qwen3 · M1 Pro 高精度"
type = "local_pipeline"
enabled = {str(enabled).lower()}

[profiles.m1-pro-hq.asr]
type = "qwen3_asr_mlx"
model_revision = "{REV_A}"
threads = 2
vad_pause_ms = 600

[profiles.m1-pro-hq.mt]
type = "qwen3_mt_mlx"
model_revision = "{REV_B}"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return cfg


def test_config_accepts_m1_pro_hq_and_example_parses(tmp_path):
    ex_copy = tmp_path / "profiles.example.toml"
    ex_copy.write_text(
        (ROOT / "engine/config/profiles.example.toml").read_text().replace(
            "chrome-extension://<extension-id>", "chrome-extension://" + "a" * 32,
        ),
        encoding="utf-8",
    )
    example = load_settings(ex_copy)
    assert "m1-pro-hq" in example.profiles
    assert example.profiles["m1-pro-hq"].enabled is False
    assert example.default_profile_id == "reazon-hy"

    settings = load_settings(_write_hq_config(tmp_path))
    hq = settings.profiles["m1-pro-hq"]
    assert hq.enabled is True
    assert hq.asr.type == "qwen3_asr_mlx"
    assert hq.mt.type == "qwen3_mt_mlx"


def test_local_backend_detects_qwen3_paths_and_missing(tmp_path):
    settings = load_settings(_write_hq_config(tmp_path))
    cache = Path(settings.cache_root)
    backend = lp.LocalBackend(cache, settings.profiles["m1-pro-hq"])
    assert backend.uses_mlx_asr is True
    assert len(backend.missing) == 7

    vad = cache / "reazonspeech-assets/silero_vad.onnx"
    vad.parent.mkdir(parents=True, exist_ok=True)
    vad.write_bytes(b"vad")
    for p in (
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/config.json",
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/model.safetensors",
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/tokenizer_config.json",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/config.json",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/model.safetensors",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/tokenizer.json",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")

    ready_backend = lp.LocalBackend(cache, settings.profiles["m1-pro-hq"])
    assert ready_backend.missing == []


def test_mlx_asr_and_mt_share_single_persistent_thread(tmp_path, monkeypatch):
    settings = load_settings(_write_hq_config(tmp_path))
    cache = Path(settings.cache_root)
    vad = cache / "reazonspeech-assets/silero_vad.onnx"
    vad.parent.mkdir(parents=True, exist_ok=True)
    vad.write_bytes(b"vad")
    monkeypatch.setattr(lp, "VAD_SHA", hashlib.sha256(b"vad").hexdigest())

    for p in (
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/config.json",
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/model.safetensors",
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/tokenizer_config.json",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/config.json",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/model.safetensors",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/tokenizer.json",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")

    mlx_threads = []
    vad_threads = []

    class FakeAsr:
        def __init__(self, snapshot, vad_path, cfg):
            mlx_threads.append(("asr_init", threading.get_ident()))

        def new_vad(self):
            vad_threads.append(("new_vad", threading.get_ident()))
            return object()

        def decode(self, samples):
            mlx_threads.append(("asr_decode", threading.get_ident()))
            return "こんにちは"

    class FakeMt:
        def __init__(self, snapshot):
            mlx_threads.append(("mt_init", threading.get_ident()))

        def new_session(self):
            return lp._NoopSession()

        @staticmethod
        def translate(session, text_ja):
            mlx_threads.append(("mt_translate", threading.get_ident()))
            return "你好。"

    def fake_vad_segments(vad_obj, frame):
        vad_threads.append(("vad_segments", threading.get_ident()))
        if frame is None:
            return
        yield 0, np.zeros(1600, dtype=np.float32)

    monkeypatch.setattr(lp, "Qwen3AsrRecognizer", FakeAsr)
    monkeypatch.setattr(lp, "Qwen3Translator", FakeMt)
    monkeypatch.setattr(lp, "vad_segments", fake_vad_segments)

    async def scenario():
        backend = lp.LocalBackend(cache, settings.profiles["m1-pro-hq"])
        emitted = []

        async def emit(item):
            emitted.append(item)

        session = await backend.open(emit)
        await session.accept_pcm(b"\x00\x00" * 1600)
        await session.finish()
        await session.aclose()
        await backend.aclose()
        return emitted

    emitted = asyncio.run(scenario())
    assert len(emitted) == 1
    assert emitted[0].text_zh == "你好。"
    mlx_tids = {tid for _, tid in mlx_threads}
    vad_tids = {tid for _, tid in vad_threads}
    assert [op for op, _ in mlx_threads] == ["asr_init", "mt_init", "asr_decode", "mt_translate"]
    assert len(mlx_tids) == 1
    assert len(vad_tids) == 1
    assert mlx_tids != vad_tids


def test_collapse_repetition_and_kana_repair():
    import mlx.core as mx

    assert lp._collapse_repetition("いうのを、" + "このように、" * 20) == "いうのを、このように、"
    assert lp._collapse_repetition("今日はいい天気ですね。") == "今日はいい天気ですね。"

    class FakeTokenizer:
        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            return messages[-1]["content"]

        def encode(self, text, add_special_tokens=False):
            return [1] * max(1, len(text))

        def decode(self, ids):
            return "".join(self._id_to_text[i] for i in ids)

    tok = FakeTokenizer()
    tok._id_to_text = {
        10: "先简要回顾副语言信息。",
        11: "先に是什么",
        12: "首先是什么",
    }
    calls = []
    tr = lp.Qwen3Translator.__new__(lp.Qwen3Translator)
    tr._mx = mx
    tr.model = object()
    tr.tokenizer = tok
    tr.sampler = object()
    tr.logits_processors = []
    tr._eos_ids = {99}

    responses = iter([([10], True)])

    def fake_step(prompt_ids, model, **kwargs):
        calls.append(len(prompt_ids))
        seq, hit_eos = next(responses)
        for tid in seq:
            yield mx.array(tid), None
        if hit_eos:
            yield mx.array(99), None

    tr._generate_step = fake_step
    assert tr.translate(lp._NoopSession(), "パラ言語情報") == "先简要回顾副语言信息。"
    assert len(calls) == 1

    calls.clear()
    responses = iter([([11], True), ([12], True)])
    assert tr.translate(lp._NoopSession(), "何であるか") == "首先是什么"
    assert len(calls) == 2


def test_smart_segmenter_and_dedup():
    class FakeSegment:
        def __init__(self, start, samples):
            self.start = start
            self.samples = samples

    class FakeVad:
        def __init__(self):
            self._speaking = True
            self._queue = []
            self._total = 0

        def accept_waveform(self, arr):
            self._total += len(arr)

        def is_speech_detected(self):
            return self._speaking

        def empty(self):
            return not self._queue

        @property
        def front(self):
            return self._queue[0]

        def pop(self):
            self._queue.pop(0)

        def flush(self):
            self._speaking = False
            self._queue.append(FakeSegment(0, np.ones(self._total, dtype=np.float32) * 0.2))

    vad = FakeVad()
    seg = lp._SmartSegmenter(vad, max_segment_s=4.5, overlap_ms=350)
    emitted = []
    # Build 6.0s of 200ms frames with an energy dip around 3.8s-4.0s
    rng = np.random.default_rng(7)
    for i in range(30):
        amp = 0.01 if i in (18, 19) else 0.25
        samples = (rng.standard_normal(3200).astype(np.float32) * amp).clip(-1.0, 1.0)
        frame = (samples * 32767.0).astype("<i2").tobytes()
        emitted.extend(seg.push(frame))
    emitted.extend(seg.push(None))

    assert len(emitted) >= 2
    assert emitted[0].dedup_before_sample == 0
    assert emitted[0].cut_reason == "energy_valley"
    assert emitted[1].dedup_before_sample > 0
    prev_end = 0
    for chunk in emitted:
        end = chunk.start_sample + len(chunk.samples)
        assert chunk.start_sample < end
        assert end > prev_end
        prev_end = end

    assert lp._dedup_boundary_ja("そういえば保育士さんって", "保育士さんって大変だよね。") == "大変だよね。"
    assert lp._dedup_boundary_ja("こんにちは", "今日はいい天気。") == "今日はいい天気。"


def test_smart_segmenter_audio_conservation_and_bounds():
    class DelayedVad:
        def __init__(self, speech_start: int, speech_end: int, confirm_after: int):
            self.speech_start = speech_start
            self.speech_end = speech_end
            self.confirm_after = confirm_after
            self._total = 0
            self._queue = []
            self._speaking = False

        def accept_waveform(self, arr):
            self._total += len(arr)
            if self._total >= self.confirm_after and self._total <= self.speech_end:
                self._speaking = True
            if self._total >= self.speech_end and self._speaking:
                self._speaking = False
                self._queue.append(type("Seg", (), {
                    "start": self.speech_start,
                    "samples": np.ones(self.speech_end - self.speech_start, dtype=np.float32) * 0.2,
                })())

        def is_speech_detected(self):
            return self._speaking

        def empty(self):
            return not self._queue

        @property
        def front(self):
            return self._queue[0]

        def pop(self):
            self._queue.pop(0)

        def flush(self):
            if self._speaking:
                self._speaking = False
                self._queue.append(type("Seg", (), {
                    "start": self.speech_start,
                    "samples": np.ones(self._total - self.speech_start, dtype=np.float32) * 0.2,
                })())

    def _check_conservation(speech_end: int, max_s: float):
        vad = DelayedVad(speech_start=0, speech_end=speech_end, confirm_after=3200)
        seg = lp._SmartSegmenter(vad, max_segment_s=max_s, overlap_ms=350)
        chunks = []
        for off in range(0, speech_end, 3200):
            n = min(3200, speech_end - off)
            frame = (np.ones(n, dtype=np.float32) * 0.2 * 32767.0).astype("<i2").tobytes()
            chunks.extend(seg.push(frame))
        chunks.extend(seg.push(None))

        covered = np.zeros(speech_end, dtype=bool)
        for c in chunks:
            assert 0 <= c.start_sample
            end = c.start_sample + len(c.samples)
            assert end <= speech_end
            covered[c.start_sample:end] = True
        assert covered.all(), f"Missing samples: {np.where(~covered)[0][:10]}"
        return chunks

    # 1. Delayed onset (first 3200 samples before VAD confirms) must be conserved in [0, 96000)
    c1 = _check_conservation(96000, 4.5)
    assert c1[0].start_sample == 0

    # 2. Short tail (<250ms past burst_cut) must be emitted rather than dropped
    c2 = _check_conservation(60480, 3.6)
    assert len(c2) >= 2 and c2[-1].cut_reason == "vad_tail"

    # 3. max_segment_s = 1.0s (<2.0s) must never overflow array bounds
    c3 = _check_conservation(48000, 1.0)
    assert len(c3) >= 2


def test_speech_cpp_token_dedup_and_error_check():
    # Preserves legitimate semantic repetition ("はいはい" followed by "はい、次に行きます")
    toks = [
        (0.40, 0.50, "は"),
        (0.50, 0.60, "い"),
        (0.65, 0.80, "、次"),
        (0.80, 1.00, "に行きます"),
    ]
    # Suppose overlap starts at sample 8000, dedup_before_sample is 8800 (+0.05s), pad_s = 0.35s
    # Midpoint of "は" (0.45s - 0.35s = 0.10s -> 8000 + 1600 = 9600 >= 8800), so "はい、次に行きます" is kept!
    kept = lp._filter_tokens_by_sample(toks, start_sample=8000, dedup_before_sample=8800, pad_s=0.35)
    assert kept == "はい、次に行きます"
    # If dedup_before_sample is 12800 (+0.30s), tokens before 0.65s are trimmed
    trimmed = lp._filter_tokens_by_sample(toks, start_sample=8000, dedup_before_sample=12800, pad_s=0.35)
    assert trimmed == "次に行きます"

    # Non-zero negative C API status must raise BackendError instead of returning ""
    rec = lp.SpeechCppNeMoRecognizer.__new__(lp.SpeechCppNeMoRecognizer)

    class FakeLib:
        def speech_status_name(self, st):
            return b"device"

        def speech_last_error(self):
            return b"mock failure"

    rec._lib = FakeLib()
    rec._SPEECH_OK = 0
    rec._SPEECH_CANCELLED = 1
    assert rec._check_status("ok", 0) == 0
    assert rec._check_status("cancel", 1) == 1
    with pytest.raises(lp.BackendError):
        rec._check_status("transcribe", -5)


def test_qwen3_kana_mask_and_cancellable_repair():
    import mlx.core as mx

    class FakeTok:
        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            return messages[-1]["content"]

        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

        def decode(self, ids, skip_special_tokens=False):
            return "不会执行"

    tr = lp.Qwen3Translator.__new__(lp.Qwen3Translator)
    tr._mx = mx
    tr.tokenizer = FakeTok()
    tr.model = object()
    tr.sampler = object()
    tr._kana_token_ids = [2, 4]
    tr._kana_bias = None
    tr._eos_ids = {99}
    tr._prompt_cache = None

    proc = tr._make_kana_mask_processor()
    tr.logits_processors = [proc]
    logits = mx.zeros((1, 6), dtype=mx.float32)
    masked = np.array(proc([], logits))[0]
    assert masked[2] < -1e6 and masked[4] < -1e6
    assert masked[0] == 0.0 and masked[1] == 0.0 and masked[3] == 0.0

    step_calls = 0

    def fake_gen_step(*args, **kwargs):
        nonlocal step_calls
        step_calls += 1
        cb = kwargs.get("prompt_progress_callback")
        if cb:
            cb(1, 2)
        yield mx.array(10), None

    tr._generate_step = fake_gen_step
    ev = threading.Event()
    ev.set()
    assert tr._run_prompt([{"role": "user", "content": "hi"}], cancel_event=ev) == ""
    assert step_calls == 0

    ev2 = threading.Event()
    def fake_gen_step_mid(*args, **kwargs):
        cb = kwargs.get("prompt_progress_callback")
        ev2.set()
        if cb:
            cb(1, 2)
        yield mx.array(10), None
    tr._generate_step = fake_gen_step_mid
    assert tr._run_prompt([{"role": "user", "content": "hi"}], cancel_event=ev2) == ""


def test_qwen3_rolling_kv_and_streaming_delta_order(tmp_path, monkeypatch):
    import mlx.core as mx

    class FakeCacheSlot:
        def __init__(self, offset):
            self.offset = offset

    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [10] * max(1, len(text))

        def decode(self, ids):
            return "你好世界"

    tr = lp.Qwen3Translator.__new__(lp.Qwen3Translator)
    tr._mx = mx
    tr.tokenizer = FakeTok()
    tr.model = object()
    tr.sampler = object()
    tr.logits_processors = []
    tr._eos_ids = {99}
    tr._prefix_len = 90
    tr._suffix_tail = "<TAIL>"
    tr._next_turn_prefix = "<NEXT>"
    tr._context_turns = 2
    tr._prompt_cache = [FakeCacheSlot(90)]
    tr._trim_prompt_cache = lambda cache, n: setattr(cache[0], "offset", cache[0].offset - n)

    seen_prompts = []
    def fake_step(suffix_ids, *args, **kwargs):
        seen_prompts.append(len(suffix_ids))
        tr._prompt_cache[0].offset += len(suffix_ids) + 4
        for tid in (1, 2, 3, 4, 99):
            yield mx.array(tid), None

    tr._generate_step = fake_step
    sess = tr.new_session()
    deltas = []
    out1 = tr.translate(sess, "A", start_sample=0, end_sample=16000, on_delta=deltas.append)
    assert out1 == "你好世界" and len(deltas) >= 1
    assert sess.turns == 1 and tr._prompt_cache[0].offset > 90

    # Turn 2 keeps KV from turn 1 and prepends _next_turn_prefix
    out2 = tr.translate(sess, "B", start_sample=16000, end_sample=32000)
    assert out2 == "你好世界" and sess.turns == 2
    assert seen_prompts[1] > seen_prompts[0]

    # Turn 3 hits max_turns=2 -> sliding-window replay retains 1 prior turn ("B") instead of hard reset!
    out3 = tr.translate(sess, "C", start_sample=32000, end_sample=48000)
    assert out3 == "你好世界" and sess.turns == 2
    assert seen_prompts[2] > seen_prompts[0]
    assert [x[0] for x in sess.history] == ["B", "C"]

    # >12.0s audio gap clears history and resets cache back to prefix_len
    _ = tr.translate(sess, "D", start_sample=48000 + 13 * lp.RATE, end_sample=48000 + 14 * lp.RATE)
    assert sess.turns == 1 and seen_prompts[3] == seen_prompts[0]
    assert [x[0] for x in sess.history] == ["D"]

    # session.close() resets cache strictly to prefix_len and clears history
    sess.close()
    assert tr._prompt_cache[0].offset == 90 and len(sess.history) == 0

    # Cancel and exception reset cache strictly to prefix_len
    ev = threading.Event()
    ev.set()
    assert tr.translate(sess, "E", cancel_event=ev) == ""
    assert tr._prompt_cache[0].offset == 90 and sess.turns == 0

    def boom_step(*args, **kwargs):
        tr._prompt_cache[0].offset += 10
        raise RuntimeError("boom")
    tr._generate_step = boom_step
    with pytest.raises(RuntimeError):
        tr.translate(sess, "F")
    assert tr._prompt_cache[0].offset == 90

    # LocalSession streaming delta strictly ordered before Caption
    settings = load_settings(_write_hq_config(tmp_path))
    cache = Path(settings.cache_root)
    vad = cache / "reazonspeech-assets/silero_vad.onnx"
    vad.parent.mkdir(parents=True, exist_ok=True)
    vad.write_bytes(b"vad")
    monkeypatch.setattr(lp, "VAD_SHA", hashlib.sha256(b"vad").hexdigest())
    for p in (
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/config.json",
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/model.safetensors",
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/tokenizer_config.json",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/config.json",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/model.safetensors",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/tokenizer.json",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")

    class FakeAsr:
        def __init__(self, *a): pass
        def new_vad(self): return object()
        def decode(self, samples, *, cancel_event=None): return "こんにちは"

    class FakeMt:
        def __init__(self, *a): pass
        def new_session(self): return lp._NoopSession()
        @staticmethod
        def translate(session, text_ja, *, cancel_event=None, start_sample=None, end_sample=None, on_delta=None):
            if on_delta:
                on_delta("你好")
            return "你好。"

    monkeypatch.setattr(lp, "Qwen3AsrRecognizer", FakeAsr)
    monkeypatch.setattr(lp, "Qwen3Translator", FakeMt)
    called = 0
    def one_seg(vad_obj, frame):
        nonlocal called
        called += 1
        if frame is not None and called == 1:
            yield 0, np.zeros(1600, dtype=np.float32)
    monkeypatch.setattr(lp, "vad_segments", one_seg)

    async def run_delta_order():
        backend = lp.LocalBackend(cache, settings.profiles["m1-pro-hq"])
        emitted = []
        session = await backend.open(lambda item: emitted.append(item) or asyncio.sleep(0))
        await session.accept_pcm(b"\x00\x00" * 1600)
        await session.finish()
        await session.aclose()
        await backend.aclose()
        return emitted

    emitted = asyncio.run(run_delta_order())
    assert len(emitted) == 2
    assert isinstance(emitted[0], lp.CaptionDelta) and emitted[0].text_zh == "你好"
    assert isinstance(emitted[1], lp.Caption) and emitted[1].text_zh == "你好。"


def test_speech_cpp_gpu_staggered_priority_scheduler(tmp_path, monkeypatch):
    cfg = tmp_path / "profiles.toml"
    cfg.write_text(
        f"""
schema_version = 1
default_profile_id = "m1-pro-nemo"
cache_root = "{tmp_path / 'cache'}"

[server]
port = 18765
allowed_origin = "chrome-extension://{'a' * 32}"

[profiles.m1-pro-nemo]
label = "NeMo-v2 GPU Staggered"
type = "local_pipeline"
enabled = true

[profiles.m1-pro-nemo.asr]
type = "speech_cpp_nemo"
model_file = "reazonspeech-nemo-619M-v2-Q8_0.gguf"
threads = 6
decoding = "beam"
device = "gpu"

[profiles.m1-pro-nemo.mt]
type = "qwen3_mt_mlx"
model_revision = "{REV_B}"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    cache = Path(settings.cache_root)
    vad = cache / "reazonspeech-assets/silero_vad.onnx"
    vad.parent.mkdir(parents=True, exist_ok=True)
    vad.write_bytes(b"vad")
    monkeypatch.setattr(lp, "VAD_SHA", hashlib.sha256(b"vad").hexdigest())
    for p in (
        cache / "speech-cpp/libspeech.dylib",
        cache / "speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/config.json",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/model.safetensors",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/tokenizer.json",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")

    active = 0
    max_concurrent = 0
    events = []

    class FakeNeMoGpu:
        def __init__(self, *a):
            pass

        def new_vad(self):
            return object()

        def decode(self, samples, *, cancel_event=None, start_sample=0, dedup_before_sample=0):
            nonlocal active, max_concurrent
            active += 1
            max_concurrent = max(max_concurrent, active)
            events.append(("asr", threading.get_ident()))
            active -= 1
            return "こんにちは"

    class FakeMt:
        def __init__(self, *a, **kw):
            pass

        def new_session(self):
            return lp._NoopSession()

        @staticmethod
        def translate(session, text_ja, *, cancel_event=None, start_sample=None, end_sample=None, on_delta=None):
            nonlocal active, max_concurrent
            active += 1
            max_concurrent = max(max_concurrent, active)
            events.append(("mt", threading.get_ident()))
            active -= 1
            return "你好。"

    monkeypatch.setattr(lp, "SpeechCppNeMoRecognizer", FakeNeMoGpu)
    monkeypatch.setattr(lp, "Qwen3Translator", FakeMt)
    calls = 0
    def two_segs(vad_obj, frame):
        nonlocal calls
        calls += 1
        if frame is not None and calls <= 2:
            yield (calls - 1) * 1600, np.zeros(1600, dtype=np.float32)
    monkeypatch.setattr(lp, "vad_segments", two_segs)

    async def scenario():
        backend = lp.LocalBackend(cache, settings.profiles["m1-pro-nemo"])
        assert backend.uses_gpu_speech_cpp is True
        assert backend.uses_gpu_scheduler is True
        emitted = []
        session = await backend.open(lambda item: emitted.append(item) or asyncio.sleep(0))
        await session.accept_pcm(b"\x00\x00" * 1600)
        await session.accept_pcm(b"\x00\x00" * 1600)
        await session.finish()
        await session.aclose()
        await backend.aclose()
        return emitted

    emitted = asyncio.run(scenario())
    assert len(emitted) == 2
    assert max_concurrent == 1
    assert [op for op, _ in events] == ["asr", "mt", "asr", "mt"]
    # Isolated threads: asr_pool != mt_pool
    assert events[0][1] != events[1][1]


def test_stage4_draft_preview_clause_gate_kv_peek_and_preemption(tmp_path, monkeypatch):
    import mlx.core as mx

    # 1. _SmartSegmenter.active_preview_snapshot non-destructive audio conservation
    class SpeakVad:
        def __init__(self, speech_end: int):
            self._total = 0
            self._end = speech_end
            self._speaking = False
            self._q = []

        def accept_waveform(self, arr):
            self._total += len(arr)
            if self._total < self._end:
                self._speaking = True
            elif self._speaking:
                self._speaking = False
                self._q.append(type("Seg", (), {
                    "start": 0,
                    "samples": np.ones(self._end, dtype=np.float32) * 0.2,
                })())

        def is_speech_detected(self):
            return self._speaking

        def empty(self):
            return not self._q

        @property
        def front(self):
            return self._q[0]

        def pop(self):
            self._q.pop(0)

        def flush(self):
            if self._speaking:
                self._speaking = False
                self._q.append(type("Seg", (), {
                    "start": 0,
                    "samples": np.ones(self._total, dtype=np.float32) * 0.2,
                })())

    vad = SpeakVad(48000)
    seg = lp._SmartSegmenter(vad, max_segment_s=4.5, overlap_ms=350)
    snaps, finals = [], []
    for off in range(0, 48000, 1024):
        n = min(1024, 48000 - off)
        frame = (np.ones(n, dtype=np.float32) * 0.2 * 32767.0).astype("<i2").tobytes()
        rel, snap = seg.push_and_preview(frame, draft_interval_s=1.2)
        finals.extend(rel)
        if snap is not None:
            snaps.append(snap)
    rel, _ = seg.push_and_preview(None, draft_interval_s=1.2)
    finals.extend(rel)
    assert len(snaps) >= 1 and snaps[0].start_sample == 0 and snaps[0].end_sample >= int(1.6 * lp.RATE)
    assert len(finals) == 1 and finals[0].start_sample == 0 and len(finals[0].samples) == 48000

    # 2. _should_emit_draft_ja SOV clause gate
    assert lp._should_emit_draft_ja("", "これ") is False
    assert lp._should_emit_draft_ja("", "保育士さんって親は") is False
    assert lp._should_emit_draft_ja("", "今日は天気が") is False
    assert lp._should_emit_draft_ja("", "私、こんにちはって") is True
    assert lp._should_emit_draft_ja("私、こんにちはって", "明日も晴れると思うんだよ") is False
    assert lp._should_emit_draft_ja("私、こんにちはって", "私、こんにちはって言") is False
    assert lp._should_emit_draft_ja("私、こんにちはって", "私、こんにちはって言ってたんだよ。") is True

    # 3. Qwen3Translator.translate_draft non-mutating KV cache invariant
    class FakeSlot:
        def __init__(self, off):
            self.offset = off

    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [10] * max(1, len(text))

        def decode(self, ids):
            return "草稿"

    tr = lp.Qwen3Translator.__new__(lp.Qwen3Translator)
    tr._mx = mx
    tr.tokenizer = FakeTok()
    tr.model = object()
    tr.sampler = object()
    tr.logits_processors = []
    tr._eos_ids = {99}
    tr._prefix_len = 90
    tr._suffix_tail = "<TAIL>"
    tr._next_turn_prefix = "<NEXT>"
    tr._prompt_cache = [FakeSlot(120)]
    tr._trim_prompt_cache = lambda cache, n: setattr(cache[0], "offset", cache[0].offset - n)

    def ok_step(suffix_ids, *a, **kw):
        tr._prompt_cache[0].offset += len(suffix_ids) + 2
        yield mx.array(1), None
        yield mx.array(99), None

    tr._generate_step = ok_step
    sess = lp._Qwen3Session(tr, max_turns=2)
    sess.turns = 1
    assert tr.translate_draft(sess, "こんにちはって言ってた") == "草稿"
    assert tr._prompt_cache[0].offset == 120 and sess.turns == 1

    ev = threading.Event()
    ev.set()
    assert tr.translate_draft(sess, "こんにちは", cancel_event=ev) == ""
    assert tr._prompt_cache[0].offset == 120 and sess.turns == 1

    def err_step(*a, **kw):
        tr._prompt_cache[0].offset += 7
        raise RuntimeError("boom")
    tr._generate_step = err_step
    with pytest.raises(RuntimeError):
        tr.translate_draft(sess, "こんにちは")
    assert tr._prompt_cache[0].offset == 120 and sess.turns == 1


def test_mlx_priority_scheduler_mt_over_asr_and_cancel(tmp_path, monkeypatch):
    settings = load_settings(_write_hq_config(tmp_path))
    cache = Path(settings.cache_root)
    vad = cache / "reazonspeech-assets/silero_vad.onnx"
    vad.parent.mkdir(parents=True, exist_ok=True)
    vad.write_bytes(b"vad")
    monkeypatch.setattr(lp, "VAD_SHA", hashlib.sha256(b"vad").hexdigest())

    for p in (
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/config.json",
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/model.safetensors",
        cache / f"hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/{REV_A}/tokenizer_config.json",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/config.json",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/model.safetensors",
        cache / f"hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/{REV_B}/tokenizer.json",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")

    order = []

    class FakeAsr:
        def __init__(self, *a):
            pass

        def new_vad(self):
            return object()

        def decode(self, samples, *, cancel_event=None):
            order.append("asr")
            return "こんにちは"

    class FakeMt:
        def __init__(self, *a):
            pass

        def new_session(self):
            return lp._NoopSession()

        @staticmethod
        def translate(session, text_ja, *, cancel_event=None):
            order.append("mt")
            return "你好。"

    call_idx = 0

    def fake_vad_segments(vad_obj, frame):
        nonlocal call_idx
        call_idx += 1
        if frame is not None and call_idx <= 2:
            yield (call_idx - 1) * 1600, np.zeros(1600, dtype=np.float32)

    monkeypatch.setattr(lp, "Qwen3AsrRecognizer", FakeAsr)
    monkeypatch.setattr(lp, "Qwen3Translator", FakeMt)
    monkeypatch.setattr(lp, "vad_segments", fake_vad_segments)

    async def scenario():
        backend = lp.LocalBackend(cache, settings.profiles["m1-pro-hq"])
        emitted = []
        session = await backend.open(lambda item: emitted.append(item) or asyncio.sleep(0))
        await session.accept_pcm(b"\x00\x00" * 1600)
        await session.accept_pcm(b"\x00\x00" * 1600)
        await session.finish()
        assert session.cancelled.is_set() is False
        await session.aclose()
        assert session.cancelled.is_set() is True
        await backend.aclose()
        return emitted

    emitted = asyncio.run(scenario())
    assert len(emitted) == 2
    assert order == ["asr", "mt", "asr", "mt"]


def test_speech_cpp_nemo_config_validation(tmp_path):
    cfg = tmp_path / "profiles.toml"
    cfg.write_text(
        f"""
schema_version = 1
default_profile_id = "reazon-hy"
cache_root = "{tmp_path / 'cache'}"

[server]
port = 18765
allowed_origin = "chrome-extension://{'a' * 32}"

[profiles.reazon-hy]
label = "ReazonSpeech"
type = "local_pipeline"
enabled = true

[profiles.reazon-hy.asr]
type = "reazon_sherpa"
model_revision = "{REV_A}"

[profiles.reazon-hy.mt]
type = "hy_mt2_mlx"
model_revision = "{REV_B}"

[profiles.m1-pro-nemo]
label = "NeMo-v2"
type = "local_pipeline"
enabled = true

[profiles.m1-pro-nemo.asr]
type = "speech_cpp_nemo"
model_file = "reazonspeech-nemo-619M-v2-Q8_0.gguf"
threads = 8
decoding = "beam"
max_segment_s = 4.5
overlap_ms = 350

[profiles.m1-pro-nemo.mt]
type = "qwen3_mt_mlx"
model_revision = "{REV_B}"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    nemo = settings.profiles["m1-pro-nemo"]
    assert nemo.asr.type == "speech_cpp_nemo"
    assert nemo.asr.threads == 8
    backend = lp.LocalBackend(Path(settings.cache_root), nemo)
    assert backend.uses_speech_cpp_asr is True
    assert len(backend.missing) == 6


def test_ane_config_fallback_and_parallel_session(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    cfg = tmp_path / "profiles.toml"
    cfg.write_text(
        f"""
schema_version = 1
default_profile_id = "reazon-hy"
cache_root = "{tmp_path / 'cache'}"

[server]
port = 18765
allowed_origin = "chrome-extension://{'a' * 32}"

[profiles.reazon-hy]
label = "ReazonSpeech"
type = "local_pipeline"
enabled = true

[profiles.reazon-hy.asr]
type = "reazon_sherpa"
model_revision = "{REV_A}"

[profiles.reazon-hy.mt]
type = "hy_mt2_mlx"
model_revision = "{REV_B}"

[profiles.m1-pro-nemo]
label = "NeMo-ANE"
type = "local_pipeline"
enabled = true

[profiles.m1-pro-nemo.asr]
type = "speech_cpp_nemo"
model_file = "reazonspeech-nemo-619M-v2-Q8_0.gguf"
threads = 6
decoding = "greedy"
device = "ane"
max_segment_s = 4.5
overlap_ms = 350
draft_interval_s = 1.2

[profiles.m1-pro-nemo.mt]
type = "qwen3_mt_mlx"
model_revision = "{REV_B}"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    nemo = settings.profiles["m1-pro-nemo"]
    assert nemo.asr.device == "ane"
    backend = lp.LocalBackend(Path(settings.cache_root), nemo)
    assert backend.uses_ane_asr is True
    assert backend.uses_gpu_scheduler is False

    # Test SpeechCppNeMoRecognizer.decode ANE -> libspeech fallback on TOO_LONG / RETIRED
    rec = lp.SpeechCppNeMoRecognizer.__new__(lp.SpeechCppNeMoRecognizer)
    rec._model = object()
    rec._pad_samples = 5600
    rec._pad_s = 0.35
    rec._decoding = b"greedy"
    rec._device = "ane"
    rec._fallback_device = "gpu"

    class FakeAne:
        retired = False
        def transcribe(self, *args, **kwargs):
            raise lp._AneFallback(2)

    rec._ane = FakeAne()
    fallback_called = []

    class FakeCppLib:
        def speech_request_new(self, _m, req_ptr):
            return 0
        def speech_request_free(self, _r):
            pass
        def speech_request_set_audio(self, _r, _p, _n, _sr):
            return 0
        def speech_request_set_string(self, _r, _k, _v):
            return 0
        def speech_request_set_bool(self, _r, _k, _v):
            return 0
        def speech_transcribe(self, _r):
            fallback_called.append(True)
            return 0
        def speech_request_result(self, _r):
            return 1
        def speech_result_untimed(self, _r):
            return b"1"
        def speech_result_text(self, _r):
            return b"\xe3\x83\x86\xe3\x82\xb9\xe3\x83\x88"

    rec._lib = FakeCppLib()
    rec._check_status = lambda _op, st: st
    out = rec.decode(np.zeros(1600, dtype=np.float32))
    assert fallback_called == [True] and out == "テスト"

    # Test parallel ANE + GPU LocalSession Draft + Final emission & preemption
    class DummyBackend:
        profile = nemo
        uses_mlx_asr = False
        uses_speech_cpp_asr = True
        uses_gpu_speech_cpp = False
        uses_ane_asr = True
        uses_gpu_scheduler = False
        vad_pool = ThreadPoolExecutor(max_workers=1)
        asr_pool = ThreadPoolExecutor(max_workers=1)
        mt_pool = ThreadPoolExecutor(max_workers=1)

        class recognizer:
            @staticmethod
            def decode(samples, *, cancel_event=None, start_sample=0, dedup_before_sample=0, decoding_override=None, pad_ms_override=None):
                return "これはテストですよね" if decoding_override == "greedy" else "本番テストです。"

        class translator:
            @staticmethod
            def translate(_sess, text_ja, **_kwargs):
                return f"正式:{text_ja}"

            @staticmethod
            def translate_draft(_sess, text_ja, **_kwargs):
                return f"草稿:{text_ja}"

    async def scenario():
        emitted = []
        sess = lp.LocalSession(
            DummyBackend(),
            object(),
            type("Sess", (), {"close": lambda self: None})(),
            lambda ev: emitted.append(ev) or asyncio.sleep(0),
            None,
        )
        snap = lp._DraftSnapshot(0, 8000, np.zeros(8000, dtype=np.float32), 0)
        final_chunk = lp._EmittedChunk(0, np.zeros(16000, dtype=np.float32), 0, "vad_pause")
        sess.segmenter.push_and_preview = lambda frame, draft_interval_s=0.0: (
            ([final_chunk], None) if frame == b"FINAL" else ([], snap)
        )
        await sess.accept_pcm(b"DRAFT")
        for _ in range(50):
            if any(isinstance(e, lp.CaptionDelta) for e in emitted):
                break
            await asyncio.sleep(0.01)
        await sess.accept_pcm(b"FINAL")
        await sess.finish()
        await sess.aclose()
        DummyBackend.vad_pool.shutdown()
        DummyBackend.asr_pool.shutdown()
        DummyBackend.mt_pool.shutdown()
        return emitted

    evts = asyncio.run(scenario())
    assert any(isinstance(e, lp.CaptionDelta) and "草稿:" in e.text_zh for e in evts)
    assert any(isinstance(e, lp.Caption) and e.text_zh == "正式:本番テストです。" for e in evts)


def test_ane_init_failure_switches_session_to_gpu_serial_scheduler(tmp_path, monkeypatch):
    cfg = tmp_path / "profiles.toml"
    cfg.write_text(
        f"""
schema_version = 1
default_profile_id = "reazon-hy"
cache_root = "{tmp_path / 'cache'}"

[server]
port = 18765
allowed_origin = "chrome-extension://{'a' * 32}"

[profiles.reazon-hy]
label = "ReazonSpeech"
type = "local_pipeline"
enabled = true

[profiles.reazon-hy.asr]
type = "reazon_sherpa"
model_revision = "{REV_A}"

[profiles.reazon-hy.mt]
type = "hy_mt2_mlx"
model_revision = "{REV_B}"

[profiles.m1-pro-nemo]
label = "NeMo-ANE"
type = "local_pipeline"
enabled = true

[profiles.m1-pro-nemo.asr]
type = "speech_cpp_nemo"
model_file = "reazonspeech-nemo-619M-v2-Q8_0.gguf"
threads = 6
decoding = "greedy"
device = "ane"
max_segment_s = 4.5
overlap_ms = 350

[profiles.m1-pro-nemo.mt]
type = "qwen3_mt_mlx"
model_revision = "{REV_B}"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    cache = Path(settings.cache_root)
    (cache / "speech-cpp").mkdir(parents=True, exist_ok=True)
    dylib_path = cache / "speech-cpp/libspeech.dylib"
    model_path = cache / "speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf"
    vad_path = cache / "reazonspeech-assets/silero_vad.onnx"
    vad_path.parent.mkdir(parents=True, exist_ok=True)
    dylib_path.write_bytes(b"")
    model_path.write_bytes(b"")
    vad_path.write_bytes(b"vad")

    monkeypatch.setattr(lp.NeMoAneBridge, "is_ready", classmethod(lambda cls, _dir: True))

    def boom_ane(*_a, **_kw):
        raise RuntimeError("ane boom")

    monkeypatch.setattr(lp, "NeMoAneBridge", type("BoomBridge", (), {
        "is_ready": classmethod(lambda cls, _dir: True),
        "__init__": boom_ane,
    }))

    class _StubFn:
        def __init__(self, ret=0):
            self.ret = ret

        def __call__(self, *_a):
            return self.ret

    class FakeCppLib:
        def __init__(self, _path):
            pass

        def __getattr__(self, name):
            if name == "speech_request_result":
                fn = _StubFn(1)
            elif name == "speech_result_untimed":
                fn = _StubFn(b"1")
            elif name in ("speech_result_text", "speech_last_error"):
                fn = _StubFn(b"")
            elif name == "speech_status_name":
                fn = _StubFn(b"ok")
            else:
                fn = _StubFn(0)
            setattr(self, name, fn)
            return fn

    monkeypatch.setattr(lp.ctypes, "CDLL", FakeCppLib)
    monkeypatch.setattr(lp, "silero_config", lambda *_a: object())

    rec = lp.SpeechCppNeMoRecognizer(dylib_path, model_path, vad_path, settings.profiles["m1-pro-nemo"].asr)
    assert rec.ane_active is False
    assert rec._ane_init_fallback_reason == "ane_init_failed"
    assert rec.last_decode_meta["backend"] == "speech_cpp_gpu"
    assert rec.last_decode_meta["fallback_reason"] == "ane_init_failed"

    backend = lp.LocalBackend(cache, settings.profiles["m1-pro-nemo"])
    backend.recognizer = rec
    assert backend.ane_runtime_active is False

    async def make_sess():
        sess = lp.LocalSession(backend, object(), lp._NoopSession(), lambda _ev: asyncio.sleep(0), None)
        assert sess._use_gpu_serial is True
        assert sess._use_ane_parallel is False
        await sess.aclose()
        await backend.aclose()

    asyncio.run(make_sess())


def test_ane_mid_session_gpu_fallback_serializes_with_mt_and_records_meta(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import time

    cfg = tmp_path / "profiles.toml"
    cfg.write_text(
        f"""
schema_version = 1
default_profile_id = "reazon-hy"
cache_root = "{tmp_path / 'cache'}"

[server]
port = 18765
allowed_origin = "chrome-extension://{'a' * 32}"

[profiles.reazon-hy]
label = "ReazonSpeech"
type = "local_pipeline"
enabled = true

[profiles.reazon-hy.asr]
type = "reazon_sherpa"
model_revision = "{REV_A}"

[profiles.reazon-hy.mt]
type = "hy_mt2_mlx"
model_revision = "{REV_B}"

[profiles.m1-pro-nemo]
label = "NeMo-ANE"
type = "local_pipeline"
enabled = true

[profiles.m1-pro-nemo.asr]
type = "speech_cpp_nemo"
model_file = "reazonspeech-nemo-619M-v2-Q8_0.gguf"
threads = 6
decoding = "greedy"
device = "ane"
draft_interval_s = 0.0
max_segment_s = 4.5
overlap_ms = 350

[profiles.m1-pro-nemo.mt]
type = "qwen3_mt_mlx"
model_revision = "{REV_B}"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    nemo = load_settings(cfg).profiles["m1-pro-nemo"]

    active_gpu = 0
    max_concurrent_gpu = 0
    gpu_mu = threading.Lock()

    class FallbackCppLib:
        def speech_request_new(self, _m, _r): return 0
        def speech_request_free(self, _r): pass
        def speech_request_set_audio(self, *_a): return 0
        def speech_request_set_string(self, *_a): return 0
        def speech_request_set_bool(self, *_a): return 0
        def speech_request_set_progress(self, *_a): return 0
        def speech_transcribe(self, _r):
            nonlocal active_gpu, max_concurrent_gpu
            with gpu_mu:
                active_gpu += 1
                max_concurrent_gpu = max(max_concurrent_gpu, active_gpu)
            time.sleep(0.03)
            with gpu_mu:
                active_gpu -= 1
            return 0
        def speech_request_result(self, _r): return 1
        def speech_result_untimed(self, _r): return b"1"
        def speech_result_text(self, _r): return b"\xe3\x83\x86\xe3\x82\xb9\xe3\x83\x88"

    rec = lp.SpeechCppNeMoRecognizer.__new__(lp.SpeechCppNeMoRecognizer)
    rec._model = object()
    rec._pad_samples = 0
    rec._pad_s = 0.0
    rec._decoding = b"greedy"
    rec._device = "ane"
    rec._fallback_device = "gpu"
    rec._ane_init_fallback_reason = None
    rec.last_decode_meta = {}
    rec._lib = FallbackCppLib()
    rec._check_status = lambda _op, st: st
    rec._ane = type("TooLongAne", (), {
        "retired": False,
        "transcribe": lambda *_a, **_kw: (_ for _ in ()).throw(lp._AneFallback(2)),
    })()

    class DummyBackend:
        profile = nemo
        uses_mlx_asr = False
        uses_speech_cpp_asr = True
        uses_gpu_speech_cpp = False
        uses_ane_asr = True
        uses_gpu_scheduler = False
        ane_runtime_active = True
        _gpu_fallback_lock = threading.Lock()
        recognizer = rec
        vad_pool = ThreadPoolExecutor(max_workers=1)
        asr_pool = ThreadPoolExecutor(max_workers=1)
        mt_pool = ThreadPoolExecutor(max_workers=1)

        class translator:
            @staticmethod
            def translate(_sess, text_ja, **_kwargs):
                nonlocal active_gpu, max_concurrent_gpu
                with gpu_mu:
                    active_gpu += 1
                    max_concurrent_gpu = max(max_concurrent_gpu, active_gpu)
                time.sleep(0.04)
                with gpu_mu:
                    active_gpu -= 1
                return f"译:{text_ja}"

    traces = []

    async def scenario():
        emitted = []
        sess = lp.LocalSession(
            DummyBackend(),
            object(),
            lp._NoopSession(),
            lambda ev: emitted.append(ev) or asyncio.sleep(0),
            lambda stage, **kw: traces.append((stage, kw)),
        )
        chunks = [
            lp._EmittedChunk(0, np.zeros(1600, dtype=np.float32), 0, "vad"),
            lp._EmittedChunk(1600, np.zeros(1600, dtype=np.float32), 0, "vad"),
        ]
        sess.segmenter.push = lambda frame: [chunks.pop(0)] if (frame is not None and chunks) else []
        await sess.accept_pcm(b"1")
        await sess.accept_pcm(b"2")
        await sess.finish()
        await sess.aclose()
        DummyBackend.vad_pool.shutdown()
        DummyBackend.asr_pool.shutdown()
        DummyBackend.mt_pool.shutdown()
        return emitted

    emitted = asyncio.run(scenario())
    assert len(emitted) == 2
    assert max_concurrent_gpu == 1
    asr_ends = [kw for st, kw in traces if st == "asr_end"]
    assert len(asr_ends) == 2
    assert all(x["asr_backend"] == "speech_cpp_gpu" and x["fallback_reason"] == "ane_too_long" for x in asr_ends)


def test_local_session_aclose_waits_for_mt_before_resetting_kv_cache():
    from concurrent.futures import ThreadPoolExecutor

    order = []
    threads = {}
    mt_entered = threading.Event()
    release_mt = threading.Event()

    class DummyBackend:
        profile = type("Prof", (), {
            "asr": type("Asr", (), {"max_segment_s": 0.0, "overlap_ms": 0, "draft_interval_s": 0.0})(),
        })()
        uses_mlx_asr = False
        uses_speech_cpp_asr = False
        uses_gpu_speech_cpp = False
        uses_ane_asr = False
        uses_gpu_scheduler = False
        vad_pool = ThreadPoolExecutor(max_workers=1)
        asr_pool = ThreadPoolExecutor(max_workers=1)
        mt_pool = ThreadPoolExecutor(max_workers=1)

        class translator:
            @staticmethod
            def translate(_sess, _text_ja, **_kwargs):
                order.append("mt_started")
                threads["mt"] = threading.get_ident()
                mt_entered.set()
                release_mt.wait(timeout=2.0)
                order.append("mt_finished")
                return "你好"

    class TrackingSession:
        def close(self):
            order.append("translation_closed")
            threads["close"] = threading.get_ident()

    async def scenario():
        sess = lp.LocalSession(DummyBackend(), object(), TrackingSession(), lambda _ev: asyncio.sleep(0), None)
        sess._enqueue_segment(lp.RecognizedSegment(1, 0, 1600, "こんにちは"))
        for _ in range(100):
            if mt_entered.is_set():
                break
            await asyncio.sleep(0.005)
        assert mt_entered.is_set()
        close_task = asyncio.create_task(sess.aclose())
        await asyncio.sleep(0.05)
        assert "translation_closed" not in order
        release_mt.set()
        await close_task
        DummyBackend.vad_pool.shutdown()
        DummyBackend.asr_pool.shutdown()
        DummyBackend.mt_pool.shutdown()

    asyncio.run(scenario())
    assert order == ["mt_started", "mt_finished", "translation_closed"]
    assert threads["mt"] == threads["close"]


def test_native_nemo_ane_idle_no_keepalive_and_timings():
    import time

    ane_dir = ROOT / ".model-cache/nemo-ane"
    gguf_path = ROOT / ".model-cache/speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf"
    if not lp.NeMoAneBridge.is_ready(ane_dir) or not gguf_path.is_file():
        pytest.skip("local ANE assets not built")

    bridge = lp.NeMoAneBridge(ane_dir, gguf_path)
    try:
        c0 = bridge.eval_count()
        assert c0 >= 1
        time.sleep(2.5)
        assert bridge.eval_count() == c0

        audio = np.zeros(lp.RATE, dtype=np.float32)
        _ = bridge.transcribe(audio, pad_samples=5600, use_beam=False)
        assert bridge.eval_count() == c0 + 1
        timings = bridge.last_timings
        assert isinstance(timings, dict)
        for key in ("frontend_ms", "predict_ms", "output_copy_ms", "decode_ms", "total_ms"):
            assert timings[key] > 0.0
        assert timings["bucket_mel"] == 256
    finally:
        bridge.close()


def test_p0_hybrid_decoding_config_and_native_ane_hybrid_mode():
    from subtitle_service.config import AsrConfig, MtConfig

    asr_cfg = AsrConfig(
        type="speech_cpp_nemo",
        model_file="reazonspeech-nemo-619M-v2-Q8_0.gguf",
        decoding="hybrid",
        device="ane",
        vad_pause_ms=180,
        max_segment_s=2.8,
        pad_ms=500,
    )
    mt_cfg = MtConfig(
        type="qwen3_mt_mlx",
        model_revision=REV_B,
        context_turns=8,
    )
    assert asr_cfg.decoding == "hybrid" and mt_cfg.context_turns == 8

    # speech.cpp fallback maps hybrid -> beam while reporting decoding='hybrid'
    rec = lp.SpeechCppNeMoRecognizer.__new__(lp.SpeechCppNeMoRecognizer)
    rec._model = object()
    rec._pad_samples = 8000
    rec._pad_s = 0.5
    rec._decoding = b"hybrid"
    rec._device = "ane"
    rec._fallback_device = "gpu"
    rec._ane = None
    rec._ane_init_fallback_reason = "ane_unavailable"
    seen_decoding = []

    class FakeCppLib:
        def speech_request_new(self, _m, _ptr): return 0
        def speech_request_free(self, _r): pass
        def speech_request_set_audio(self, _r, _p, _n, _sr): return 0
        def speech_request_set_string(self, _r, key, val):
            if key == rec._OPT_DECODING:
                seen_decoding.append(val)
            return 0
        def speech_request_set_bool(self, _r, _k, _v): return 0
        def speech_transcribe(self, _r): return 0
        def speech_request_result(self, _r): return 1
        def speech_result_untimed(self, _r): return b"1"
        def speech_result_text(self, _r): return b"\xe3\x81\xaf\xe3\x81\x84\xe3\x80\x82"

    rec._lib = FakeCppLib()
    rec._check_status = lambda _op, st: st
    out = rec.decode(np.zeros(lp.RATE, dtype=np.float32))
    assert out == "はい。"
    assert seen_decoding == [b"beam"]
    assert rec.last_decode_meta["decoding"] == "hybrid"

    ane_dir = ROOT / ".model-cache/nemo-ane"
    gguf_path = ROOT / ".model-cache/speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf"
    if lp.NeMoAneBridge.is_ready(ane_dir) and gguf_path.is_file():
        bridge = lp.NeMoAneBridge(ane_dir, gguf_path)
        try:
            c0 = bridge.eval_count()
            _ = bridge.transcribe(np.zeros(2 * lp.RATE, dtype=np.float32), pad_samples=8000, use_beam=2)
            assert bridge.eval_count() == c0 + 1
        finally:
            bridge.close()


def test_p0_draft_regression_guard_recovers_collapsed_final():
    pcm = np.zeros(lp.RATE * 3, dtype=np.float32)

    # 1. Sufficient final passes through unchanged without invoking beam retry
    item_ok = lp._PendingAudio(
        1, 0, lp.RATE * 3, pcm, best_draft_ja="来週末どうするの？", best_draft_end_sample=int(lp.RATE * 2.0)
    )
    called = []
    txt, act = lp._guard_final_against_draft(
        "来週末どうするの？どうしよう。",
        item_ok,
        retry_beam_fn=lambda: called.append(True) or "unused",
    )
    assert act == "none" and txt == "来週末どうするの？どうしよう。" and not called

    # 2. Collapsed final recovered by beam retry
    item_collapsed = lp._PendingAudio(
        2, 0, lp.RATE * 4, pcm, best_draft_ja="麻美、来週末どうすんの。", best_draft_end_sample=int(lp.RATE * 2.5)
    )
    txt, act = lp._guard_final_against_draft(
        "どう",
        item_collapsed,
        retry_beam_fn=lambda: "麻美、来週末どうすんの？どうしようかな。",
    )
    assert act == "beam_recovered" and txt == "麻美、来週末どうすんの？どうしようかな。"

    # 3. Two-speaker loud suffix merges preserved draft prefix + tail final when beam also collapsed
    item_split_speakers = lp._PendingAudio(
        3, 0, lp.RATE * 4, pcm, best_draft_ja="麻美、そろそろ寝なさい。", best_draft_end_sample=int(lp.RATE * 2.4)
    )
    txt, act = lp._guard_final_against_draft(
        "はい。",
        item_split_speakers,
        retry_beam_fn=lambda: "はい。",
    )
    assert act == "merged_draft_tail" and txt == "麻美、そろそろ寝なさい。 はい。"

    # 4. Empty final falls back to draft cleanly
    txt, act = lp._guard_final_against_draft("", item_split_speakers, retry_beam_fn=lambda: "")
    assert act == "fallback_draft" and txt == "麻美、そろそろ寝なさい。"


def test_p1_pure_punctuation_asr_skipped_before_mt():
    from concurrent.futures import ThreadPoolExecutor

    class DummyBackend:
        profile = type("Prof", (), {
            "asr": type("Asr", (), {"max_segment_s": 0.0, "overlap_ms": 0, "draft_interval_s": 0.0})(),
        })()
        uses_mlx_asr = False
        uses_speech_cpp_asr = True
        uses_gpu_speech_cpp = False
        uses_ane_asr = True
        uses_gpu_scheduler = False
        ane_runtime_active = True
        _gpu_fallback_lock = threading.Lock()
        vad_pool = ThreadPoolExecutor(max_workers=1)
        asr_pool = ThreadPoolExecutor(max_workers=1)
        mt_pool = ThreadPoolExecutor(max_workers=1)
        asr_outputs = iter(["。", "！？", "こんにちは"])
        mt_calls = []

        class recognizer:
            last_decode_meta = {"backend": "ane", "fallback_reason": None, "timings": None}

            @classmethod
            def decode(cls, *_args, **_kwargs):
                return next(DummyBackend.asr_outputs)

        class translator:
            @staticmethod
            def translate(_sess, text_ja, **_kwargs):
                DummyBackend.mt_calls.append(text_ja)
                return f"ZH:{text_ja}"

    traces = []
    emitted = []

    async def scenario():
        sess = lp.LocalSession(
            DummyBackend(),
            object(),
            type("Sess", (), {"close": lambda self: None})(),
            lambda ev: emitted.append(ev) or asyncio.sleep(0),
            lambda stage, **kw: traces.append({"stage": stage, **kw}),
        )
        chunks = [
            lp._EmittedChunk(i * 16000, np.zeros(16000, dtype=np.float32), 0, "vad_natural")
            for i in range(3)
        ]
        idx = 0

        def fake_push(frame):
            nonlocal idx
            if frame is not None and idx < len(chunks):
                ch = chunks[idx]
                idx += 1
                return [ch]
            return []

        sess.segmenter.push = fake_push
        for _ in range(3):
            await sess.accept_pcm(b"\x00\x00" * 1600)
        await sess.finish()
        await sess.aclose()
        DummyBackend.vad_pool.shutdown()
        DummyBackend.asr_pool.shutdown()
        DummyBackend.mt_pool.shutdown()

    asyncio.run(scenario())
    assert DummyBackend.mt_calls == ["こんにちは"]
    assert [e.text_zh for e in emitted] == ["ZH:こんにちは"]
    asr_ends = [t for t in traces if t["stage"] == "asr_end"]
    assert len(asr_ends) == 3
    assert asr_ends[0].get("mt_skipped") == "punct_only"
    assert asr_ends[1].get("mt_skipped") == "punct_only"
    assert "mt_skipped" not in asr_ends[2]


def test_r2_kana_repair_requires_true_eos_and_tracks_tokens_and_latency():
    import mlx.core as mx

    class FakeTokenizer:
        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            return messages[-1]["content"]

        def encode(self, text, add_special_tokens=False):
            return [1] * max(1, len(text))

        def decode(self, ids):
            return "".join(self._id_to_text[i] for i in ids)

    tok = FakeTokenizer()
    tok._id_to_text = {
        1: "字",
        10: "まず",  # parent output containing kana
        11: "首先完整。",  # valid non-kana repair
        12: "",  # empty repair
        13: "まだ仮名。",  # kana again
    }
    tr = lp.Qwen3Translator.__new__(lp.Qwen3Translator)
    tr._mx = mx
    tr.model = object()
    tr.tokenizer = tok
    tr.sampler = object()
    tr.logits_processors = []
    tr._eos_ids = {99}
    tr._prompt_cache = None

    def _run_case(mode: str, *, cancel_on_repair: bool = False):
        call_idx = 0
        cancel_ev = threading.Event()

        def step(prompt_ids, model, **kwargs):
            nonlocal call_idx
            call_idx += 1
            if call_idx == 1:
                yield mx.array(10), None
                yield mx.array(99), None
                return
            if mode == "eos":
                yield mx.array(11), None
                yield mx.array(99), None
            elif mode == "length_limit":
                for _ in range(kwargs.get("max_tokens", 8)):
                    yield mx.array(1), None
            elif mode == "cancel":
                if cancel_on_repair:
                    cancel_ev.set()
                yield mx.array(11), None
                yield mx.array(99), None
            elif mode == "exception":
                raise RuntimeError("boom")
            elif mode == "empty":
                yield mx.array(99), None
            elif mode == "kana_again":
                yield mx.array(13), None
                yield mx.array(99), None

        tr._generate_step = step
        out = tr.translate(lp._NoopSession(), "まず何ですか", cancel_event=cancel_ev, max_tokens=6)
        return out, dict(tr.last_translate_meta)

    out_ok, meta_ok = _run_case("eos")
    assert out_ok == "首先完整。"
    assert meta_ok["valid"] is True and meta_ok["stop_reason"] == "eos" and meta_ok["repaired"] is True
    assert meta_ok["parent_gen_tokens"] == 1 and meta_ok["repair_gen_tokens"] == 1 and meta_ok["gen_tokens"] == 2
    assert meta_ok["total_latency_ms"] >= meta_ok["repair_latency_ms"]

    out_lim, meta_lim = _run_case("length_limit")
    assert out_lim == "" and meta_lim["valid"] is False
    assert meta_lim["stop_reason"] == "length_limit" and meta_lim["repair_eos_seen"] is False
    assert meta_lim["gen_tokens"] == 7

    out_can, meta_can = _run_case("cancel", cancel_on_repair=True)
    assert out_can == "" and meta_can["valid"] is False and meta_can["stop_reason"] == "cancelled"

    out_exc, meta_exc = _run_case("exception")
    assert out_exc == "" and meta_exc["valid"] is False and meta_exc["stop_reason"] == "error"

    out_emp, meta_emp = _run_case("empty")
    assert out_emp == "" and meta_emp["valid"] is False

    out_kana, meta_kana = _run_case("kana_again")
    assert out_kana == "" and meta_kana["valid"] is False and meta_kana.get("kana_leak") is True

    # Verify LocalSession blocks truncated repair from emitting Caption and emits CaptionDiscard when deltas existed
    emitted = []
    from types import SimpleNamespace
    from concurrent.futures import ThreadPoolExecutor

    class FakeLocalBackend:
        uses_ane_asr = False
        uses_gpu_scheduler = False
        uses_speech_cpp_asr = False
        profile = SimpleNamespace(asr=SimpleNamespace(max_segment_s=0.0, overlap_ms=350, draft_interval_s=0.0))
        translator = tr
        vad_pool = ThreadPoolExecutor(max_workers=1)
        asr_pool = ThreadPoolExecutor(max_workers=1)
        mt_pool = ThreadPoolExecutor(max_workers=1)

    async def verify_session():
        def step_limit(prompt_ids, model, **kwargs):
            if step_limit.n == 0:
                step_limit.n += 1
                yield mx.array(10), None
                yield mx.array(99), None
                return
            for _ in range(4):
                yield mx.array(1), None

        step_limit.n = 0
        tr._generate_step = step_limit
        b = FakeLocalBackend()
        sess = lp.LocalSession(b, object(), lp._NoopSession(), lambda ev: emitted.append(ev) or asyncio.sleep(0), None)
        sess._enqueue_segment(lp.RecognizedSegment(1, 0, 1600, "まず"))
        await sess.pending.put(None)
        await sess.mt_task
        await sess.aclose()
        b.vad_pool.shutdown()
        b.asr_pool.shutdown()
        b.mt_pool.shutdown()

    asyncio.run(verify_session())
    assert not any(isinstance(e, lp.Caption) for e in emitted)
    assert any(isinstance(e, lp.CaptionDiscard) and e.reason == "length_limit" for e in emitted)


def test_r4_gpu_fallback_timed_all_old_returns_empty_not_full_text():
    import ctypes

    rec = lp.SpeechCppNeMoRecognizer.__new__(lp.SpeechCppNeMoRecognizer)
    rec._lock = threading.Lock()
    rec._model = object()
    rec._device = "ane"
    rec._ane = None
    rec._ane_init_fallback_reason = "ane_retired"
    rec._pad_samples = 8000
    rec._decoding = b"hybrid"
    rec._fallback_device = "gpu"
    rec.last_decode_meta = {}

    scenario = {"tokens": [(0.60, 0.69, "前の"), (0.70, 0.80, "区間")], "untimed": 0, "full": "前の区間"}

    class FakeLib:
        def speech_request_new(self, _model, _req_ptr):
            return 0

        def speech_request_set_audio(self, *_args):
            return 0

        def speech_request_set_string(self, *_args):
            return 0

        def speech_request_set_bool(self, *_args):
            return 0

        def speech_request_set_progress(self, *_args):
            return 0

        def speech_transcribe(self, _req):
            return 0

        def speech_request_result(self, _req):
            return 22

        def speech_result_untimed(self, _res):
            return scenario["untimed"]

        def speech_result_token_count(self, _res):
            return len(scenario["tokens"])

        def speech_result_token(self, _res, idx, st_ptr, en_ptr, tp_ptr):
            st, en, tok_s = scenario["tokens"][idx]
            st_ptr._obj.value = st
            en_ptr._obj.value = en
            tp_ptr._obj.value = tok_s.encode("utf-8")
            return 0

        def speech_result_text(self, _res):
            return scenario["full"].encode("utf-8")

        def speech_request_free(self, _req):
            return None

    rec._lib = FakeLib()
    pcm = np.zeros(16000, dtype=np.float32)

    # All-old: midpoints 0.645/0.75 - 0.5 pad = 0.145s/0.25s = 2320/4000, dedup_before_sample=12500 -> MUST be ""
    assert rec.decode(pcm, start_sample=0, dedup_before_sample=12500) == ""

    # Partly-new: second token midpoint at 1.40s -> 1.40-0.5=0.90s=14400 >= 12500 -> returns only new token
    scenario["tokens"] = [(0.60, 0.69, "前の"), (1.35, 1.45, "続き")]
    assert rec.decode(pcm, start_sample=0, dedup_before_sample=12500) == "続き"

    # Untimed: falls back to full result text
    scenario["untimed"] = 1
    assert rec.decode(pcm, start_sample=0, dedup_before_sample=12500) == "前の区間"


def test_r5_ane_scheduler_prevents_stale_draft_resurrection_after_empty_final_and_new_draft():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    a_draft_started = threading.Event()
    release_a_draft = threading.Event()
    b_draft_done = threading.Event()
    emitted = []

    class InterleavedBackend:
        uses_ane_asr = True
        ane_runtime_active = True
        uses_gpu_scheduler = False
        uses_speech_cpp_asr = True
        uses_mlx_asr = False
        _gpu_fallback_lock = threading.Lock()
        profile = SimpleNamespace(asr=SimpleNamespace(max_segment_s=0.0, overlap_ms=350, draft_interval_s=0.4))
        vad_pool = ThreadPoolExecutor(max_workers=1)
        asr_pool = ThreadPoolExecutor(max_workers=1)
        mt_pool = ThreadPoolExecutor(max_workers=1)

        class recognizer:
            last_decode_meta = {"backend": "ane", "fallback_reason": None, "timings": None}

            @staticmethod
            def decode(samples, **kwargs):
                st = kwargs.get("start_sample", 0)
                ov = kwargs.get("decoding_override")
                if ov == "greedy":
                    return "古いドラフトの文ですよ。" if st < 32000 else "新しいBドラフトの文ですよ。"
                return ""  # A overlap final decodes empty!

        class translator:
            @staticmethod
            def translate(_sess, text_ja, **_kwargs):
                return ""

            @staticmethod
            def translate_draft(_sess, ja, *, cancel_event=None):
                if "古い" in ja:
                    a_draft_started.set()
                    release_a_draft.wait(timeout=2.0)
                    return "过期草稿A"
                b_draft_done.set()
                return "新片段B"

    async def scenario():
        b = InterleavedBackend()
        sess = lp.LocalSession(b, object(), lp._NoopSession(), lambda ev: emitted.append(ev) or asyncio.sleep(0), None)
        step = 0

        def fake_push(frame, draft_interval_s=0.0):
            nonlocal step
            step += 1
            if step == 1:
                return [], lp._DraftSnapshot(0, 16000, np.zeros(16000, dtype=np.float32), 0)
            if step == 2:
                return [lp._EmittedChunk(0, np.zeros(32000, dtype=np.float32), 16000, "vad_tail")], None
            if step == 3:
                return [], lp._DraftSnapshot(32000, 48000, np.zeros(16000, dtype=np.float32), 0)
            return [], None

        sess.segmenter.push_and_preview = fake_push
        await sess.accept_pcm(b"\x00\x00" * 1600)
        assert await asyncio.to_thread(a_draft_started.wait, 2.0)

        # A final arrives (cancels draft A); A overlap final decodes empty -> B draft starts immediately
        await sess.accept_pcm(b"\x00\x00" * 1600)
        await asyncio.sleep(0.05)
        await sess.accept_pcm(b"\x00\x00" * 1600)

        # Unblock stale Draft A MT while Draft B is starting/completing
        release_a_draft.set()
        assert await asyncio.to_thread(b_draft_done.wait, 2.0)
        await asyncio.sleep(0.05)
        await sess.finish()
        await sess.aclose()
        b.vad_pool.shutdown()
        b.asr_pool.shutdown()
        b.mt_pool.shutdown()

    asyncio.run(scenario())
    texts = [e.text_zh for e in emitted if isinstance(e, lp.CaptionDelta)]
    assert "过期草稿A" not in texts
    assert "新片段B" in texts


def test_r1_ane_parallel_empty_seg2_does_not_discard_translating_seg1_preview_and_finish_discards_orphan():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    seg1_mt_started = threading.Event()
    release_seg1_mt = threading.Event()
    emitted = []

    class ParallelRaceBackend:
        uses_ane_asr = True
        ane_runtime_active = True
        uses_gpu_scheduler = False
        uses_speech_cpp_asr = True
        uses_mlx_asr = False
        _gpu_fallback_lock = threading.Lock()
        profile = SimpleNamespace(asr=SimpleNamespace(max_segment_s=0.0, overlap_ms=350, draft_interval_s=0.4))
        vad_pool = ThreadPoolExecutor(max_workers=1)
        asr_pool = ThreadPoolExecutor(max_workers=1)
        mt_pool = ThreadPoolExecutor(max_workers=1)

        class recognizer:
            last_decode_meta = {"backend": "ane", "fallback_reason": None, "timings": None}

            @staticmethod
            def decode(samples, **kwargs):
                st = kwargs.get("start_sample", 0)
                if kwargs.get("decoding_override") == "greedy":
                    return "古いドラフトの文ですよ。"
                return "本番の一句目。" if st < 32000 else ""

        class translator:
            @staticmethod
            def translate_draft(_sess, ja, *, cancel_event=None):
                return "第一句预览"

            @staticmethod
            def translate(_sess, text_ja, **_kwargs):
                seg1_mt_started.set()
                release_seg1_mt.wait(timeout=2.0)
                return "第一句终稿。"

    async def scenario_race():
        b = ParallelRaceBackend()
        sess = lp.LocalSession(b, object(), lp._NoopSession(), lambda ev: emitted.append(ev) or asyncio.sleep(0), None)
        step = 0

        def fake_push(frame, draft_interval_s=0.0):
            nonlocal step
            step += 1
            if step == 1:
                return [], lp._DraftSnapshot(0, 16000, np.zeros(16000, dtype=np.float32), 0)
            if step == 2:
                return [
                    lp._EmittedChunk(0, np.zeros(32000, dtype=np.float32), 0, "vad_natural"),
                    lp._EmittedChunk(32000, np.zeros(16000, dtype=np.float32), 32000, "vad_tail"),
                ], None
            return [], None

        sess.segmenter.push_and_preview = fake_push
        await sess.accept_pcm(b"\x00\x00" * 1600)
        await asyncio.sleep(0.05)
        await sess.accept_pcm(b"\x00\x00" * 1600)
        assert await asyncio.to_thread(seg1_mt_started.wait, 2.0)
        await asyncio.sleep(0.05)
        # Empty seg2 MUST NOT discard seg1's active preview while seg1 is translating!
        assert not any(isinstance(e, lp.CaptionDiscard) for e in emitted)
        release_seg1_mt.set()
        await sess.finish()
        await sess.aclose()
        b.vad_pool.shutdown()
        b.asr_pool.shutdown()
        b.mt_pool.shutdown()

    asyncio.run(scenario_race())
    assert [type(e).__name__ for e in emitted] == ["CaptionDelta", "Caption"]
    assert emitted[1].text_zh == "第一句终稿。"

    # Also test finish() with orphan preview (no final segment emitted) emits CaptionDiscard("session_finished")
    emitted_finish = []

    class OrphanPreviewBackend:
        uses_ane_asr = True
        ane_runtime_active = True
        uses_gpu_scheduler = False
        uses_speech_cpp_asr = True
        uses_mlx_asr = False
        _gpu_fallback_lock = threading.Lock()
        profile = SimpleNamespace(asr=SimpleNamespace(max_segment_s=0.0, overlap_ms=350, draft_interval_s=0.4))
        vad_pool = ThreadPoolExecutor(max_workers=1)
        asr_pool = ThreadPoolExecutor(max_workers=1)
        mt_pool = ThreadPoolExecutor(max_workers=1)

        class recognizer:
            last_decode_meta = {"backend": "ane", "fallback_reason": None, "timings": None}

            @staticmethod
            def decode(*_args, **_kwargs):
                return "未確定の長いプレビュー文。"

        class translator:
            @staticmethod
            def translate_draft(_sess, _ja, *, cancel_event=None):
                return "未完成预览"

            @staticmethod
            def translate(*_args, **_kwargs):
                return ""

    async def scenario_orphan_finish():
        b = OrphanPreviewBackend()
        sess = lp.LocalSession(b, object(), lp._NoopSession(), lambda ev: emitted_finish.append(ev) or asyncio.sleep(0), None)
        sent = False

        def fake_push(frame, draft_interval_s=0.0):
            nonlocal sent
            if frame is not None and not sent:
                sent = True
                return [], lp._DraftSnapshot(0, 16000, np.zeros(16000, dtype=np.float32), 0)
            return [], None

        sess.segmenter.push_and_preview = fake_push
        await sess.accept_pcm(b"\x00\x00" * 1600)
        await asyncio.sleep(0.05)
        await sess.finish()
        await sess.aclose()
        b.vad_pool.shutdown()
        b.asr_pool.shutdown()
        b.mt_pool.shutdown()

    asyncio.run(scenario_orphan_finish())
    assert [type(e).__name__ for e in emitted_finish] == ["CaptionDelta", "CaptionDiscard"]
    assert emitted_finish[1].reason == "session_finished"


def test_r4_nemo_ane_bridge_timed_empty_detok_does_not_fallback_to_full_buffer():
    import ctypes

    bridge = lp.NeMoAneBridge.__new__(lp.NeMoAneBridge)
    bridge._handle = 1
    bridge._retired_logged = False
    bridge._has_timings = False
    bridge._CANCEL_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
    bridge.last_timings = None

    class FakeAneLib:
        def nemo_ane_retired(self, _h):
            return 0

        def nemo_ane_transcribe(self, _h, _ptr, _n, _pad, _beam, _cb, _ud, out_buf, _cap, toks, _max_t, n_toks, *_rest):
            raw = "前の区間".encode("utf-8")
            ctypes.memmove(out_buf, raw, len(raw))
            toks[0].token_id = 5
            toks[0].frame = 20  # 20 * 1280 - 5600 = 20000 >= 12000
            n_toks._obj.value = 1
            return 0

        def nemo_ane_detokenize(self, _h, _ids, _n, detok_buf, _cap):
            ctypes.memmove(detok_buf, b"   ", 3)
            return 0

    bridge._lib = FakeAneLib()
    out = bridge.transcribe(np.zeros(16000, dtype=np.float32), pad_samples=5600, use_beam=0, dedup_before_sample=12000)
    assert out == ""


def test_nemo_ane_diag_abi_parity_merge_first_and_features():
    import ctypes
    import json
    import math

    ane_dir = ROOT / ".model-cache/nemo-ane"
    gguf_path = ROOT / ".model-cache/speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf"
    if not lp.NeMoAneBridge.is_ready(ane_dir) or not gguf_path.is_file():
        pytest.skip("local ANE assets not built")

    class _Features(ctypes.Structure):
        _fields_ = [
            ("mel_frames", ctypes.c_int32),
            ("enc_frames", ctypes.c_int32),
            ("bucket_mel", ctypes.c_int32),
            ("mel_mean", ctypes.c_double),
            ("mel_std", ctypes.c_double),
            ("enc_l2_norm", ctypes.c_double),
        ]

    bridge = lp.NeMoAneBridge(ane_dir, gguf_path)
    try:
        lib = bridge._lib
        lib.nemo_ane_transcribe_diag.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            lp.NeMoAneBridge._CANCEL_CB,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(lp._NemoAneToken),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.nemo_ane_transcribe_diag.restype = ctypes.c_int
        lib.nemo_ane_inspect_features.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_Features),
        ]
        lib.nemo_ane_inspect_features.restype = ctypes.c_int

        t = np.linspace(0.0, 1.6, int(1.6 * lp.RATE), endpoint=False, dtype=np.float32)
        env = 0.5 * (1.0 - np.cos(2.0 * np.pi * 2.5 * t))
        rng = np.random.default_rng(7)
        pcm = np.ascontiguousarray(
            (env * (0.04 * np.sin(2.0 * np.pi * 220.0 * t) + 0.02 * rng.standard_normal(t.size))).astype(np.float32)
        )
        pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cancel_cb = lp.NeMoAneBridge._CANCEL_CB(lambda _ud: 0)

        for mode in (0, 1, 2):
            prod_buf = ctypes.create_string_buffer(8192)
            prod_toks = (lp._NemoAneToken * 512)()
            prod_n = ctypes.c_int32(0)
            tok_txt_buf = ctypes.create_string_buffer(8192)
            rc_prod = lib.nemo_ane_transcribe(
                bridge._handle,
                pcm_ptr,
                pcm.size,
                5600,
                mode,
                cancel_cb,
                None,
                prod_buf,
                len(prod_buf),
                prod_toks,
                512,
                ctypes.byref(prod_n),
                tok_txt_buf,
                len(tok_txt_buf),
            )
            diag_buf = ctypes.create_string_buffer(8192)
            diag_toks = (lp._NemoAneToken * 512)()
            diag_n = ctypes.c_int32(0)
            triggered = ctypes.c_int32(0)
            nbest_buf = ctypes.create_string_buffer(32768)
            rc_diag = lib.nemo_ane_transcribe_diag(
                bridge._handle,
                pcm_ptr,
                pcm.size,
                5600,
                mode,
                cancel_cb,
                None,
                diag_buf,
                len(diag_buf),
                diag_toks,
                512,
                ctypes.byref(diag_n),
                ctypes.byref(triggered),
                nbest_buf,
                len(nbest_buf),
            )
            assert rc_prod == 0 and rc_diag == 0
            assert diag_buf.value.decode("utf-8") == prod_buf.value.decode("utf-8")
            assert [(diag_toks[i].token_id, diag_toks[i].frame) for i in range(diag_n.value)] == [
                (prod_toks[i].token_id, prod_toks[i].frame) for i in range(prod_n.value)
            ]
            if mode == 1:
                assert triggered.value == 1
                nbest = json.loads(nbest_buf.value.decode("utf-8"))
                assert isinstance(nbest, list) and len(nbest) >= 1

        for mode in (3, 4):
            diag_buf = ctypes.create_string_buffer(8192)
            diag_toks = (lp._NemoAneToken * 512)()
            diag_n = ctypes.c_int32(0)
            triggered = ctypes.c_int32(0)
            nbest_buf = ctypes.create_string_buffer(32768)
            rc_diag = lib.nemo_ane_transcribe_diag(
                bridge._handle,
                pcm_ptr,
                pcm.size,
                5600,
                mode,
                cancel_cb,
                None,
                diag_buf,
                len(diag_buf),
                diag_toks,
                512,
                ctypes.byref(diag_n),
                ctypes.byref(triggered),
                nbest_buf,
                len(nbest_buf),
            )
            assert rc_diag == 0
            _ = diag_buf.value.decode("utf-8")
            if mode == 3:
                assert triggered.value == 1
                nbest = json.loads(nbest_buf.value.decode("utf-8"))
                assert isinstance(nbest, list) and len(nbest) >= 1
                assert {"rank", "raw_score", "norm_score", "n_tokens", "text"} <= set(nbest[0].keys())
                assert nbest[0]["rank"] == 1
                assert isinstance(nbest[0]["n_tokens"], int)
                assert isinstance(nbest[0]["text"], str)

        feat = _Features()
        rc_feat = lib.nemo_ane_inspect_features(bridge._handle, pcm_ptr, pcm.size, 5600, ctypes.byref(feat))
        assert rc_feat == 0
        assert feat.mel_frames > 0 and feat.enc_frames > 0
        assert feat.bucket_mel in (256, 560, 1024)
        assert math.isfinite(feat.mel_mean) and math.isfinite(feat.mel_std) and math.isfinite(feat.enc_l2_norm)
        assert feat.enc_l2_norm >= 0.0

        stale_buf = ctypes.create_string_buffer(b"stale", 256)
        stale_toks = (lp._NemoAneToken * 8)()
        stale_n = ctypes.c_int32(7)
        stale_trig = ctypes.c_int32(1)
        stale_nbest = ctypes.create_string_buffer(b"stale", 256)
        rc_bad_mode = lib.nemo_ane_transcribe_diag(
            bridge._handle,
            pcm_ptr,
            pcm.size,
            5600,
            99,
            cancel_cb,
            None,
            stale_buf,
            len(stale_buf),
            stale_toks,
            8,
            ctypes.byref(stale_n),
            ctypes.byref(stale_trig),
            stale_nbest,
            len(stale_nbest),
        )
        assert rc_bad_mode == -1
        assert stale_buf.value == b""
        assert stale_n.value == 0
        assert stale_trig.value == 0
        assert stale_nbest.value == b"[]"

        stale_buf.value = b"stale"
        stale_n.value = 7
        stale_trig.value = 1
        stale_nbest.value = b"stale"
        cancel_yes = lp.NeMoAneBridge._CANCEL_CB(lambda _ud: 1)
        rc_cancel = lib.nemo_ane_transcribe_diag(
            bridge._handle,
            pcm_ptr,
            pcm.size,
            5600,
            1,
            cancel_yes,
            None,
            stale_buf,
            len(stale_buf),
            stale_toks,
            8,
            ctypes.byref(stale_n),
            ctypes.byref(stale_trig),
            stale_nbest,
            len(stale_nbest),
        )
        assert rc_cancel == 1
        assert stale_buf.value == b""
        assert stale_n.value == 0
        assert stale_trig.value == 0
        assert stale_nbest.value == b"[]"
    finally:
        bridge.close()


def test_hy_mt3_mlx_config_backend_and_lifecycle_contract(tmp_path, monkeypatch):
    ex_copy = tmp_path / "profiles.example.toml"
    ex_copy.write_text(
        (ROOT / "engine/config/profiles.example.toml").read_text(encoding="utf-8").replace(
            "chrome-extension://<extension-id>", "chrome-extension://" + "a" * 32,
        ),
        encoding="utf-8",
    )
    example = load_settings(ex_copy)
    assert "m1-pro-nemo-hymt3" in example.profiles
    hy_profile = example.profiles["m1-pro-nemo-hymt3"]
    assert hy_profile.enabled is False
    assert hy_profile.mt.type == "hy_mt3_mlx"
    assert hy_profile.mt.context_turns == 4

    cfg_path = tmp_path / "profiles_hy.toml"
    cache = tmp_path / "cache"
    cfg_path.write_text(
        f"""
schema_version = 1
default_profile_id = "m1-pro-nemo-hymt3"
cache_root = "{cache}"

[server]
port = 18765
allowed_origin = "chrome-extension://{'a' * 32}"

[profiles.m1-pro-nemo-hymt3]
label = "Hy-MT3"
type = "local_pipeline"
enabled = true

[profiles.m1-pro-nemo-hymt3.asr]
type = "speech_cpp_nemo"
model_file = "reazonspeech-nemo-619M-v2-Q8_0.gguf"
threads = 4
decoding = "hybrid"
device = "ane"

[profiles.m1-pro-nemo-hymt3.mt]
type = "hy_mt3_mlx"
model_revision = "{REV_B}"
context_turns = 4
""".strip()
        + "\n",
        encoding="utf-8",
    )
    settings = load_settings(cfg_path)
    backend = lp.LocalBackend(Path(settings.cache_root), settings.profiles["m1-pro-nemo-hymt3"])
    assert len(backend.missing) == 6  # dylib, gguf, vad, config, safetensors, tokenizer.json

    vad = cache / "reazonspeech-assets/silero_vad.onnx"
    vad.parent.mkdir(parents=True, exist_ok=True)
    vad.write_bytes(b"vad")
    monkeypatch.setattr(lp, "VAD_SHA", hashlib.sha256(b"vad").hexdigest())
    for p in (
        cache / "speech-cpp/libspeech.dylib",
        cache / "speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf",
        cache / f"hub/models--Xylolabs--Hy-MT3-1.8B-MLX-8bit/snapshots/{REV_B}/config.json",
        cache / f"hub/models--Xylolabs--Hy-MT3-1.8B-MLX-8bit/snapshots/{REV_B}/model.safetensors",
        cache / f"hub/models--Xylolabs--Hy-MT3-1.8B-MLX-8bit/snapshots/{REV_B}/tokenizer.json",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")

    ready = lp.LocalBackend(Path(settings.cache_root), settings.profiles["m1-pro-nemo-hymt3"])
    assert ready.missing == []
    assert ready.mt_path == cache / f"hub/models--Xylolabs--Hy-MT3-1.8B-MLX-8bit/snapshots/{REV_B}"

    calls = []

    class FakeSpeechAsr:
        def __init__(self, dylib, model, vad_p, cfg):
            calls.append(("asr", threading.get_ident()))

        def new_vad(self):
            return object()

    class FakeHyMt3:
        def __init__(self, snapshot, *, context_turns: int = 2):
            calls.append(("mt", snapshot, context_turns, threading.get_ident()))

    monkeypatch.setattr(lp, "SpeechCppNeMoRecognizer", FakeSpeechAsr)
    monkeypatch.setattr(lp, "HyMt3Translator", FakeHyMt3)
    asyncio.run(ready.warmup())
    try:
        mt_call = [c for c in calls if c[0] == "mt"]
        assert len(mt_call) == 1
        assert mt_call[0][1] == ready.mt_path and mt_call[0][2] == 4
    finally:
        asyncio.run(ready.aclose())


def test_hy_mt3_translator_eos_kana_mask_kv_rollback_and_session_discard():
    import mlx.core as mx
    from subtitle_service.backend import Caption, CaptionDelta, CaptionDiscard

    class FakeCacheEntry:
        def __init__(self):
            self.offset = 0

    class FakeTok:
        eos_token_ids = {120020}
        vocab_size = 5
        _id_to_text = {0: "的", 1: "好", 2: "あ", 3: "吗", 4: "。", 120020: "<|eos|>"}

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            parts = []
            for m in messages:
                if m["role"] == "system":
                    parts.append(f"<bos>{m['content']}<sys>")
                elif m["role"] == "user":
                    parts.append(f"<usr>{m['content']}")
                else:
                    parts.append(f"<ast>{m['content']}<end>")
            if add_generation_prompt:
                parts.append("<ast>")
            return "".join(parts)

        def encode(self, text, add_special_tokens=False):
            return [max(0, min(4, ord(c) % 5)) for c in text]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self._id_to_text.get(int(i), "") for i in ids)

    tr = lp.HyMt3Translator.__new__(lp.HyMt3Translator)
    tr._mx = mx
    tr.model = object()
    tr.tokenizer = FakeTok()
    tr.sampler = object()
    tr._eos_ids = {120020}
    tr._kana_token_ids = [2]
    tr._kana_bias = None
    tr._context_turns = 4
    tr._next_turn_prefix = lp.HyMt3Translator.TURN_END_PREFIX
    tr._suffix_tail = "<ast>"
    prefix_ids = tr.tokenizer.encode(f"<bos>{lp.HyMt3Translator.SYSTEM_PROMPT}<sys><usr>请翻译以下日语台词为简体中文：\n")
    tr._prefix_ids = prefix_ids
    tr._prefix_len = len(prefix_ids)
    cache_entry = FakeCacheEntry()
    cache_entry.offset = tr._prefix_len
    tr._prompt_cache = [cache_entry]
    tr._cache_tokens = list(prefix_ids)

    def fake_trim(_cache, count):
        cache_entry.offset = max(0, cache_entry.offset - int(count))

    tr._trim_prompt_cache = fake_trim
    ban = tr._make_kana_mask_processor()
    masked = ban([], mx.zeros((1, 5), dtype=mx.float32))
    assert float(masked[0, 2]) < -1e6 and float(masked[0, 1]) == 0.0
    tr.logits_processors = [ban]

    # Rolling EOS commit advances cache ledger cleanly, while length_limit rolls back KV and rejects delivery.
    session = tr.new_session()
    assert len(tr._cache_tokens) == tr._prefix_len

    def step_eos(prompt_ids, model, prompt_cache=None, **kwargs):
        cache_entry.offset += len(prompt_ids)
        for tid in (1, 4, 120020):
            cache_entry.offset += 1
            yield mx.array(tid), None

    tr._generate_step = step_eos
    res_ok = tr.translate(session, "よし", max_tokens=16)
    assert res_ok == "好。" and tr.last_translate_meta["stop_reason"] == "eos" and tr.last_translate_meta["valid"] is True
    assert len(session.history) == 1
    committed_tokens = list(tr._cache_tokens)

    emitted = []
    from types import SimpleNamespace
    from concurrent.futures import ThreadPoolExecutor

    class FakeLocalBackend:
        uses_ane_asr = False
        uses_gpu_scheduler = False
        uses_speech_cpp_asr = False
        profile = SimpleNamespace(asr=SimpleNamespace(max_segment_s=0.0, overlap_ms=350, draft_interval_s=0.0))
        translator = tr
        vad_pool = ThreadPoolExecutor(max_workers=1)
        asr_pool = ThreadPoolExecutor(max_workers=1)
        mt_pool = ThreadPoolExecutor(max_workers=1)

    async def _emit(ev):
        emitted.append(ev)

    captured = {}

    async def verify_session():
        def step_limit(prompt_ids, model, prompt_cache=None, **kwargs):
            cache_entry.offset += len(prompt_ids)
            for _ in range(kwargs.get("max_tokens", 256)):
                cache_entry.offset += 1
                yield mx.array(1), None

        tr._generate_step = step_limit
        local_sess = lp.LocalSession(backend_fake, object(), session, _emit, None)
        local_sess._enqueue_segment(lp.RecognizedSegment(segment_id=1, start_sample=0, end_sample=16000, text_ja="長い台詞"))
        await local_sess.pending.put(None)
        await local_sess.mt_task
        captured["history_len"] = len(session.history)
        captured["offset"] = cache_entry.offset
        captured["cache_tokens"] = list(tr._cache_tokens)
        await local_sess.aclose()

    backend_fake = FakeLocalBackend()
    try:
        asyncio.run(verify_session())
    finally:
        backend_fake.vad_pool.shutdown(wait=True)
        backend_fake.asr_pool.shutdown(wait=True)
        backend_fake.mt_pool.shutdown(wait=True)

    assert any(isinstance(e, CaptionDelta) and not isinstance(e, CaptionDiscard) for e in emitted)
    assert any(isinstance(e, CaptionDiscard) and e.reason == "length_limit" for e in emitted)
    assert not any(isinstance(e, Caption) for e in emitted)
    assert tr.last_translate_meta["stop_reason"] == "length_limit" and tr.last_translate_meta["valid"] is False
    # KV cache rolled back cleanly to pre-turn offset and history still preserves turn 1 only (before aclose reset)
    assert captured["history_len"] == 1
    assert captured["offset"] == tr.last_translate_meta["cache_offset_before"]
    assert captured["offset"] == len(captured["cache_tokens"])
    assert committed_tokens[: captured["offset"]] == captured["cache_tokens"]
    assert len(session.history) == 0 and cache_entry.offset == tr._prefix_len

    # Verify cancelled translation also rolls back KV cleanly and emits valid=False
    cancel_ev = threading.Event()
    pre_cancel_offset = cache_entry.offset
    pre_cancel_tokens = list(tr._cache_tokens)

    def step_cancel(prompt_ids, model, prompt_cache=None, **kwargs):
        cache_entry.offset += len(prompt_ids)
        cache_entry.offset += 1
        yield mx.array(1), None
        cancel_ev.set()
        yield mx.array(3), None

    tr._generate_step = step_cancel
    out_cancel = tr.translate(session, "待って", cancel_event=cancel_ev, max_tokens=16)
    assert out_cancel == ""
    assert tr.last_translate_meta["stop_reason"] == "cancelled" and tr.last_translate_meta["valid"] is False
    assert cache_entry.offset == pre_cancel_offset and tr._cache_tokens == pre_cancel_tokens


def test_hy_mt3_translator_init_validates_eos_ids(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    import mlx.core as mx

    class StubCache:
        def __init__(self):
            self.offset = 0

    class StubTok:
        def __init__(self, eos_ids):
            self.eos_token_ids = eos_ids
            self.vocab_size = 4
            self._id_to_text = {0: "的", 1: "好", 2: "あ", 3: "。", 120020: "<eos>"}

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            return f"<bos>{messages[0]['content']}<sys><usr>{messages[1]['content']}<ast>"

        def encode(self, text, add_special_tokens=False):
            return [1, 3]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self._id_to_text.get(int(i), "") for i in ids)

    eos_holder = {"ids": {120020}}
    mlx_lm = ModuleType("mlx_lm")
    mlx_lm.generate = lambda *_a, **_kw: ""
    mlx_lm.load = lambda *_a, **_kw: (object(), StubTok(eos_holder["ids"]))
    mlx_lm_gen = ModuleType("mlx_lm.generate")

    def fake_gen_step(prompt_ids, *_a, prompt_cache=None, **_kw):
        if prompt_cache:
            prompt_cache[0].offset += len(prompt_ids)
        if _kw.get("max_tokens", 0) > 0:
            if prompt_cache:
                prompt_cache[0].offset += 1
            yield mx.array(120020), None

    mlx_lm_gen.generate_step = fake_gen_step
    mlx_lm_cache = ModuleType("mlx_lm.models.cache")
    mlx_lm_cache.make_prompt_cache = lambda _m: [StubCache()]
    mlx_lm_cache.trim_prompt_cache = lambda c, n: setattr(c[0], "offset", max(0, c[0].offset - int(n)))
    mlx_lm_sample = ModuleType("mlx_lm.sample_utils")
    mlx_lm_sample.make_logits_processors = lambda **_kw: []
    mlx_lm_sample.make_sampler = lambda **_kw: object()

    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.generate", mlx_lm_gen)
    monkeypatch.setitem(sys.modules, "mlx_lm.models", ModuleType("mlx_lm.models"))
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", mlx_lm_cache)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", mlx_lm_sample)

    tr = lp.HyMt3Translator(tmp_path, context_turns=4)
    assert tr._eos_ids == {120020} and tr._kana_token_ids == [2]

    eos_holder["ids"] = {151643}
    with pytest.raises(ValueError, match="Unexpected EOS"):
        lp.HyMt3Translator(tmp_path, context_turns=4)

    eos_holder["ids"] = {120020, 151643}
    with pytest.raises(ValueError, match="Unexpected EOS"):
        lp.HyMt3Translator(tmp_path, context_turns=4)


def test_nemo_ane_w8a32_decoder_modes_and_midbeam_cancel():
    import ctypes
    import json

    ane_dir = ROOT / ".model-cache/nemo-ane"
    gguf_path = ROOT / ".model-cache/speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf"
    if not lp.NeMoAneBridge.is_ready(ane_dir) or not gguf_path.is_file():
        pytest.skip("local ANE assets not built")

    bridge = lp.NeMoAneBridge(ane_dir, gguf_path)
    try:
        lib = bridge._lib
        lib.nemo_ane_transcribe_diag.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            lp.NeMoAneBridge._CANCEL_CB,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(lp._NemoAneToken),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.nemo_ane_transcribe_diag.restype = ctypes.c_int

        t = np.linspace(0.0, 2.4, int(2.4 * lp.RATE), endpoint=False, dtype=np.float32)
        env = 0.5 * (1.0 - np.cos(2.0 * np.pi * 1.8 * t))
        rng = np.random.default_rng(19)
        pcm = np.ascontiguousarray(
            (
                env
                * (
                    0.05 * np.sin(2.0 * np.pi * 240.0 * t)
                    + 0.03 * np.sin(2.0 * np.pi * 620.0 * t)
                    + 0.02 * rng.standard_normal(t.size)
                )
            ).astype(np.float32)
        )
        pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        never_cancel = lp.NeMoAneBridge._CANCEL_CB(lambda _ud: 0)

        for mode in (0, 1, 2):
            prod_buf = ctypes.create_string_buffer(8192)
            prod_toks = (lp._NemoAneToken * 512)()
            prod_n = ctypes.c_int32(0)
            tok_txt_buf = ctypes.create_string_buffer(8192)
            rc_prod = lib.nemo_ane_transcribe(
                bridge._handle,
                pcm_ptr,
                pcm.size,
                5600,
                mode,
                never_cancel,
                None,
                prod_buf,
                len(prod_buf),
                prod_toks,
                512,
                ctypes.byref(prod_n),
                tok_txt_buf,
                len(tok_txt_buf),
            )
            diag_buf = ctypes.create_string_buffer(8192)
            diag_toks = (lp._NemoAneToken * 512)()
            diag_n = ctypes.c_int32(0)
            triggered = ctypes.c_int32(0)
            nbest_buf = ctypes.create_string_buffer(32768)
            rc_diag = lib.nemo_ane_transcribe_diag(
                bridge._handle,
                pcm_ptr,
                pcm.size,
                5600,
                mode,
                never_cancel,
                None,
                diag_buf,
                len(diag_buf),
                diag_toks,
                512,
                ctypes.byref(diag_n),
                ctypes.byref(triggered),
                nbest_buf,
                len(nbest_buf),
            )
            assert rc_prod == 0 and rc_diag == 0
            assert diag_buf.value.decode("utf-8") == prod_buf.value.decode("utf-8")
            assert [(diag_toks[i].token_id, diag_toks[i].frame) for i in range(diag_n.value)] == [
                (prod_toks[i].token_id, prod_toks[i].frame) for i in range(prod_n.value)
            ]

        mode4_triggered = None
        for mode in (3, 4):
            diag_buf = ctypes.create_string_buffer(8192)
            diag_toks = (lp._NemoAneToken * 512)()
            diag_n = ctypes.c_int32(0)
            triggered = ctypes.c_int32(0)
            nbest_buf = ctypes.create_string_buffer(32768)
            rc_diag = lib.nemo_ane_transcribe_diag(
                bridge._handle,
                pcm_ptr,
                pcm.size,
                5600,
                mode,
                never_cancel,
                None,
                diag_buf,
                len(diag_buf),
                diag_toks,
                512,
                ctypes.byref(diag_n),
                ctypes.byref(triggered),
                nbest_buf,
                len(nbest_buf),
            )
            assert rc_diag == 0
            nbest = json.loads(nbest_buf.value.decode("utf-8"))
            if mode == 3:
                assert triggered.value == 1 and isinstance(nbest, list) and len(nbest) >= 1
            else:
                mode4_triggered = int(triggered.value)
                assert mode4_triggered == 1 and isinstance(nbest, list) and len(nbest) >= 1

        calls = {"n": 0}

        def cancel_after_8(_ud):
            calls["n"] += 1
            return 1 if calls["n"] >= 8 else 0

        mid_cb = lp.NeMoAneBridge._CANCEL_CB(cancel_after_8)
        stale_buf = ctypes.create_string_buffer(b"stale", 256)
        stale_toks = (lp._NemoAneToken * 8)()
        stale_n = ctypes.c_int32(5)
        stale_trig = ctypes.c_int32(1)
        stale_nbest = ctypes.create_string_buffer(b"stale", 256)
        rc_mid = lib.nemo_ane_transcribe_diag(
            bridge._handle,
            pcm_ptr,
            pcm.size,
            5600,
            1,
            mid_cb,
            None,
            stale_buf,
            len(stale_buf),
            stale_toks,
            8,
            ctypes.byref(stale_n),
            ctypes.byref(stale_trig),
            stale_nbest,
            len(stale_nbest),
        )
        assert rc_mid == 1
        assert calls["n"] == 8
        assert stale_buf.value == b""
        assert stale_n.value == 0
        assert stale_trig.value == 0
        assert stale_nbest.value == b"[]"

        calls_prod = {"n": 0}

        def cancel_prod_8(_ud):
            calls_prod["n"] += 1
            return 1 if calls_prod["n"] >= 8 else 0

        prod_mid_cb = lp.NeMoAneBridge._CANCEL_CB(cancel_prod_8)
        stale_prod_buf = ctypes.create_string_buffer(b"stale", 256)
        stale_prod_n = ctypes.c_int32(5)
        tok_txt_buf = ctypes.create_string_buffer(256)
        rc_prod_mid = lib.nemo_ane_transcribe(
            bridge._handle,
            pcm_ptr,
            pcm.size,
            5600,
            1,
            prod_mid_cb,
            None,
            stale_prod_buf,
            len(stale_prod_buf),
            stale_toks,
            8,
            ctypes.byref(stale_prod_n),
            tok_txt_buf,
            len(tok_txt_buf),
        )
        assert rc_prod_mid == 1
        assert calls_prod["n"] == 8
        assert stale_prod_buf.value == b""
        assert stale_prod_n.value == 0
    finally:
        bridge.close()


def test_bgm_hallucination_filter_contract():
    class SpyGate:
        def __init__(self, speech: bool):
            self.speech = speech
            self.calls: list[int] = []

        def has_speech(self, samples, **_kw):
            self.calls.append(len(samples))
            return self.speech

    short_pcm = np.zeros(int(1.2 * lp.RATE), dtype=np.float32)
    gate_low = SpyGate(False)
    assert lp.filter_bgm_hallucination("うん。", short_pcm, speech_gate=gate_low) == ("うん。", None)
    assert gate_low.calls == []

    long_pcm = np.zeros(int(2.5 * lp.RATE), dtype=np.float32)
    # 12 speech chars over 2.5s = 4.8 cps (>= 4.5): real dialogue bypasses gate cleanly.
    dense_ja = "あいうえおかきくけこさし"
    assert lp.filter_bgm_hallucination(dense_ja, long_pcm, speech_gate=gate_low) == (dense_ja, None)
    assert gate_low.calls == []

    # Sparse output (2 chars / 2.5s = 0.8 cps) invokes gate: low prob suppressed, speech kept.
    assert lp.filter_bgm_hallucination("うん。", long_pcm, speech_gate=gate_low) == ("", "bgm_low_speech_prob")
    assert gate_low.calls == [len(long_pcm)]

    gate_high = SpyGate(True)
    assert lp.filter_bgm_hallucination("うん。", long_pcm, speech_gate=gate_high) == ("うん。", None)
    assert gate_high.calls == [len(long_pcm)]

    # Verify SpeechCppNeMoRecognizer.decode slices owned_audio at dedup_before_sample - start_sample
    rec = lp.SpeechCppNeMoRecognizer.__new__(lp.SpeechCppNeMoRecognizer)
    rec._model = object()
    rec._pad_samples = 8000
    rec._pad_s = 0.5
    rec._decoding = b"hybrid"
    rec._device = "ane"
    rec._fallback_device = "gpu"
    rec._ane = type("FakeAne", (), {
        "retired": False,
        "last_timings": None,
        "transcribe": lambda _self, *_a, **_kw: "よいしょ。",
    })()
    owned_gate = SpyGate(False)
    rec._speech_gate = owned_gate
    rec._speech_gate_failed = False

    # 2.5s total with 0.35s left overlap: owned portion is 2.15s (>= 1.5s, 4/2.15 = 1.86 cps) -> gated!
    samples_overlap = np.zeros(int(2.5 * lp.RATE), dtype=np.float32)
    out = rec.decode(
        samples_overlap,
        start_sample=10000,
        dedup_before_sample=10000 + int(0.35 * lp.RATE),
    )
    assert out == ""
    assert owned_gate.calls == [int(2.15 * lp.RATE)]
    assert rec.last_decode_meta["bgm_filtered"] == "bgm_low_speech_prob"

    # Also test speech.cpp untimed fallback path uses full unpadded audio length when untimed
    rec._ane = None
    rec._ane_init_fallback_reason = "ane_retired"
    untimed_gate = SpyGate(False)
    rec._speech_gate = untimed_gate
    rec._speech_gate_failed = False

    class FakeCppUntimedLib:
        def speech_request_new(self, _m, _rp):
            return 0

        def speech_request_free(self, _r):
            pass

        def speech_request_set_audio(self, *_a):
            return 0

        def speech_request_set_string(self, *_a):
            return 0

        def speech_request_set_bool(self, *_a):
            return 0

        def speech_transcribe(self, _r):
            return 0

        def speech_request_result(self, _r):
            return 1

        def speech_result_untimed(self, _r):
            return b"1"

        def speech_result_text(self, _r):
            return "よいしょ。".encode("utf-8")

    rec._lib = FakeCppUntimedLib()
    out_fb = rec.decode(
        samples_overlap,
        start_sample=10000,
        dedup_before_sample=10000 + int(0.35 * lp.RATE),
    )
    assert out_fb == ""
    assert rec.last_decode_meta["backend"] == "speech_cpp_gpu"
    assert rec.last_decode_meta["bgm_filtered"] == "bgm_low_speech_prob"
    assert untimed_gate.calls == [len(samples_overlap)]


def test_local_session_bgm_filtered_skips_draft_guard_and_discards_preview(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from subtitle_service.app import Connection

    class StubTranslator:
        last_translate_meta = {"stop_reason": "eos", "valid": True}

        @staticmethod
        def translate_draft(_tr, text_ja, cancel_event=None):
            return "草稿译文" if text_ja else ""

        @staticmethod
        def translate(_tr, text_ja, **_kw):
            return "终态译文" if text_ja else ""

    class FakeWs:
        def __init__(self):
            self.sent = []

        async def send_json(self, payload):
            self.sent.append(payload)

    class FakeVad:
        def __init__(self):
            self._emitted = False

        def accept_waveform(self, _arr):
            pass

        def is_speech_detected(self):
            return not self._emitted

        def empty(self):
            return True

        def flush(self):
            pass

    for use_ane_parallel, scenario_mode in (
        (True, "final_bgm_filtered"),
        (True, "final_empty_after_draft"),
        (True, "retry_beam_bgm_filtered"),
        (False, "final_empty_after_draft"),
    ):
        call_modes: list[int] = []

        class FakeAne:
            retired = False
            last_timings = {"total_ms": 15.0}

            def transcribe(self, _audio, *, use_beam, **_kw):
                call_modes.append(int(use_beam))
                if use_beam == 0:
                    return "以前被错误识别的草稿句子。"
                if scenario_mode == "final_bgm_filtered" and len(call_modes) == 2:
                    return "よいしょ。"
                if scenario_mode == "retry_beam_bgm_filtered" and use_beam == 1:
                    return "うん。"
                return ""

        rec = lp.SpeechCppNeMoRecognizer.__new__(lp.SpeechCppNeMoRecognizer)
        rec._model = object()
        rec._pad_samples = 8000
        rec._pad_s = 0.5
        rec._decoding = b"hybrid"
        rec._device = "ane"
        rec._fallback_device = "gpu"
        rec._ane = FakeAne()
        rec._speech_gate = type("NoSpeechGate", (), {"has_speech": lambda _self, *_a, **_kw: False})()
        rec._speech_gate_failed = False
        rec._speech_gate_lock = threading.Lock()
        rec.last_decode_meta = {}

        class StubBackend:
            uses_mlx_asr = False
            uses_speech_cpp_asr = True
            uses_gpu_scheduler = not use_ane_parallel
            uses_ane_asr = True
            ane_runtime_active = use_ane_parallel
            recognizer = rec
            translator = StubTranslator()
            asr_pool = ThreadPoolExecutor(max_workers=1)
            mt_pool = ThreadPoolExecutor(max_workers=1)
            vad_pool = ThreadPoolExecutor(max_workers=1)
            _gpu_fallback_lock = threading.Lock()
            profile = SimpleNamespace(
                asr=SimpleNamespace(max_segment_s=2.8, overlap_ms=350, draft_interval_s=0.0)
            )

        traces = []

        def record(stage, **fields):
            traces.append((stage, fields))

        async def scenario():
            b = StubBackend()
            ws = FakeWs()
            conn = Connection(ws, None)
            conn.session_id = "s-test"
            conn.active = True
            conn.accepted = int(5.0 * lp.RATE)
            sess = lp.LocalSession(b, FakeVad(), lp._NoopSession(), conn.emit, record)
            # Trigger real draft -> final -> Connection.emit lifecycle
            snap = lp._DraftSnapshot(0, int(1.8 * lp.RATE), np.zeros(int(1.8 * lp.RATE), dtype=np.float32), 0)
            sess._pending_draft = snap
            if use_ane_parallel:
                sess._ane_asr_ready.set()
                for _ in range(100):
                    if any(m.get("type") == "caption_delta" for m in ws.sent):
                        break
                    await asyncio.sleep(0.01)
            else:
                sess._work_ready.set()
                for _ in range(100):
                    if any(m.get("type") == "caption_delta" for m in ws.sent):
                        break
                    await asyncio.sleep(0.01)
            assert any(m.get("type") == "caption_delta" and m.get("text_zh") == "草稿译文" for m in ws.sent)

            item = lp._PendingAudio(
                segment_id=7,
                start_sample=0,
                end_sample=int(2.5 * lp.RATE),
                samples=np.zeros(int(2.5 * lp.RATE), dtype=np.float32),
                has_overlap=False,
                dedup_before_sample=0,
                best_draft_ja=sess._active_draft_best[2] if sess._active_draft_best else "以前被错误识别的草稿句子。",
                best_draft_end_sample=int(1.8 * lp.RATE),
            )
            sess._asr_queue.append(item)
            if use_ane_parallel:
                sess._asr_input_done = True
                sess._ane_asr_ready.set()
                await asyncio.shield(sess._cpp_asr_task)
                await asyncio.shield(sess.mt_task)
            else:
                sess._input_done = True
                sess._work_ready.set()
                await asyncio.shield(sess.mt_task)
            await sess.aclose()
            b.asr_pool.shutdown()
            b.mt_pool.shutdown()
            b.vad_pool.shutdown()
            return ws.sent

        sent_msgs = asyncio.run(scenario())
        assert not any(m.get("type") == "caption" for m in sent_msgs), (use_ane_parallel, scenario_mode, sent_msgs)
        assert any(m.get("type") == "caption_discard" and m.get("reason") == "asr_empty" for m in sent_msgs), (
            use_ane_parallel, scenario_mode, sent_msgs
        )
        asr_ends = [f for st, f in traces if st == "asr_end"]
        assert len(asr_ends) == 1
        assert asr_ends[0]["text_ja"] == ""
        assert asr_ends[0]["bgm_filtered"] == "bgm_low_speech_prob"
        assert asr_ends[0]["mt_skipped"] == "bgm_low_speech_prob"
        assert "draft_guard" not in asr_ends[0]


def test_nemo_ane_hybrid_confidence_floor_and_silero_gate_real_assets():
    import ctypes
    import json

    ane_dir = ROOT / ".model-cache/nemo-ane"
    gguf_path = ROOT / ".model-cache/speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf"
    vad_path = ROOT / ".model-cache/reazonspeech-assets/silero_vad.onnx"
    if not lp.NeMoAneBridge.is_ready(ane_dir) or not gguf_path.is_file() or not vad_path.is_file():
        pytest.skip("local ANE or Silero VAD assets not present")

    gate = lp.SileroSpeechGate(vad_path)
    t = np.linspace(0.0, 2.5, int(2.5 * lp.RATE), endpoint=False, dtype=np.float32)
    bgm_tone = (
        0.03 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.02 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.01 * np.sin(2.0 * np.pi * 440.0 * t)
    ).astype(np.float32)
    max_p, n05, n_fr = gate.speech_stats(bgm_tone)
    assert n_fr >= 75 and n05 == 0 and max_p < 0.45
    assert gate.has_speech(bgm_tone) is False
    assert lp.filter_bgm_hallucination("よいしょ。", bgm_tone, speech_gate=gate) == ("", "bgm_low_speech_prob")

    bridge = lp.NeMoAneBridge(ane_dir, gguf_path)
    try:
        lib = bridge._lib
        lib.nemo_ane_transcribe_diag.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            lp.NeMoAneBridge._CANCEL_CB,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(lp._NemoAneToken),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.nemo_ane_transcribe_diag.restype = ctypes.c_int

        pcm = np.ascontiguousarray(bgm_tone, dtype=np.float32)
        pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        never_cancel = lp.NeMoAneBridge._CANCEL_CB(lambda _ud: 0)
        outputs = {}
        for mode in (0, 1, 2):
            prod_buf = ctypes.create_string_buffer(8192)
            prod_toks = (lp._NemoAneToken * 512)()
            prod_n = ctypes.c_int32(0)
            rc_prod = lib.nemo_ane_transcribe(
                bridge._handle, pcm_ptr, pcm.size, 8000, mode, never_cancel, None,
                prod_buf, len(prod_buf), prod_toks, 512, ctypes.byref(prod_n), None, 0,
            )
            diag_buf = ctypes.create_string_buffer(8192)
            diag_toks = (lp._NemoAneToken * 512)()
            diag_n = ctypes.c_int32(0)
            triggered = ctypes.c_int32(0)
            nbest_buf = ctypes.create_string_buffer(32768)
            rc_diag = lib.nemo_ane_transcribe_diag(
                bridge._handle, pcm_ptr, pcm.size, 8000, mode, never_cancel, None,
                diag_buf, len(diag_buf), diag_toks, 512, ctypes.byref(diag_n), ctypes.byref(triggered), nbest_buf, len(nbest_buf),
            )
            assert rc_prod == 0 and rc_diag == 0
            assert prod_buf.value == diag_buf.value
            outputs[mode] = (diag_buf.value, json.loads(nbest_buf.value.decode("utf-8")), int(triggered.value))
        assert outputs[2][2] == 1
        if outputs[2][1] and outputs[2][1][0]["norm_score"] < -0.75:
            assert outputs[2][0] == outputs[0][0]
    finally:
        bridge.close()


def test_smart_segmenter_vad_preroll_postroll_and_profiles_overlap(tmp_path):
    ex_copy = tmp_path / "profiles.example.toml"
    ex_copy.write_text(
        (ROOT / "engine/config/profiles.example.toml").read_text(encoding="utf-8").replace(
            "chrome-extension://<extension-id>", "chrome-extension://" + "a" * 32,
        ),
        encoding="utf-8",
    )
    settings = load_settings(ex_copy)
    for pid in ("m1-pro-nemo", "m1-pro-nemo-hymt3"):
        asr_cfg = settings.profiles[pid].asr
        assert asr_cfg.max_segment_s == 2.8
        assert asr_cfg.overlap_ms == 450
        assert asr_cfg.vad_preroll_ms == 200
        assert asr_cfg.vad_postroll_ms == 100
        assert asr_cfg.vad_pause_ms == 180
        assert asr_cfg.pad_ms == 500

    class WindowedVad:
        def __init__(self, windows: list[tuple[int, int]]):
            self._windows = list(windows)
            self._total = 0
            self._speaking = False
            self._q = []

        def accept_waveform(self, arr):
            self._total += len(arr)
            self._speaking = False
            for ws, we in list(self._windows):
                if self._total >= we + 2880 and (self._total - len(arr)) < we + 2880:
                    # Realistic Silero ~180ms silence hangover: segment pops >=180ms after speech end
                    self._windows.remove((ws, we))
                    self._q.append(type("Seg", (), {
                        "start": ws,
                        "samples": np.zeros(we - ws, dtype=np.float32),
                    })())
                elif ws <= self._total < we + 2880:
                    self._speaking = True

        def is_speech_detected(self):
            return self._speaking

        def empty(self):
            return not self._q

        @property
        def front(self):
            return self._q[0]

        def pop(self):
            self._q.pop(0)

        def flush(self):
            self._speaking = False

    # Build 6.0s of 200ms frames with distinct amplitude ramps; silent gap > 1.2s before second speech window
    # Window 1: [3200, 19200) -> expected preroll [0, 3200) + postroll [19200, 20800) => [0, 20800)
    # Window 2: [51200, 64000) -> 2.0s after Window 1 (>1.5s trim window, preroll [48000, 51200) must survive!)
    #                              expected postroll clamped at flush vs total_samples [48000, 65600)
    total = 80000
    pcm = (np.arange(total, dtype=np.float32) / float(total))
    vad = WindowedVad([(3200, 19200), (51200, 64000)])
    seg = lp._SmartSegmenter(vad, max_segment_s=2.8, overlap_ms=450, vad_preroll_ms=200, vad_postroll_ms=100)
    chunks = []
    for off in range(0, total, 3200):
        frame = (pcm[off : off + 3200] * 32767.0).astype("<i2").tobytes()
        chunks.extend(seg.push(frame))
    chunks.extend(seg.push(None))

    assert len(chunks) == 2
    assert chunks[0].cut_reason == "vad_natural"
    assert chunks[0].start_sample == 0
    assert len(chunks[0].samples) == 20800
    assert np.isclose(chunks[0].samples[1600], pcm[1600], atol=1e-4)

    assert chunks[1].cut_reason == "vad_natural"
    assert chunks[1].start_sample == 48000
    assert len(chunks[1].samples) == 17600
    assert np.isclose(chunks[1].samples[0], pcm[48000], atol=1e-4)

    # Burst split followed by vad_tail also receives postroll_samples clamped by total_samples
    pcm_burst = np.ones(64000, dtype=np.float32) * 0.2
    vad_burst = WindowedVad([(0, 51200)])
    seg_b = lp._SmartSegmenter(vad_burst, max_segment_s=2.8, overlap_ms=450, vad_preroll_ms=200, vad_postroll_ms=100)
    emitted_b = []
    for off in range(0, 64000, 3200):
        frame = (pcm_burst[off : off + 3200] * 32767.0).astype("<i2").tobytes()
        emitted_b.extend(seg_b.push(frame))
    emitted_b.extend(seg_b.push(None))
    assert emitted_b[0].cut_reason == "energy_valley"
    assert emitted_b[-1].cut_reason == "vad_tail"
    assert emitted_b[-1].start_sample + len(emitted_b[-1].samples) == 51200 + 1600


def test_nemo_ane_and_speech_cpp_watermark_dual_dedup_parity():
    import ctypes

    # Setup 2-chunk sequence where Chunk 1 ends at abs=35520 and Chunk 2 has dedup_before=40000.
    # Watermark cut = min(40000, 35520 + 1280) = 36800 recovers "よね" at abs=38880 after _dedup_boundary_ja!
    scenario = {
        "full_text": "そうだねカートなかった",
        "ane_tokens": [(101, 30), (102, 34)],  # frame*1280 - 8000 + 0 -> 30400, 35520
        "cpp_tokens": [(2.35, 2.45, "そうだね"), (2.67, 2.77, "カートなかった")],  # (mid - 0.5)*16000 -> 30400, 35520
        "detok_map": {
            (101, 102): "そうだねカートなかった",
            (202, 203, 204): "なかったよねです。",
            (204,): "です。",
        },
        "untimed": 0,
        "cpp_timestamps_calls": [],
    }

    bridge = lp.NeMoAneBridge.__new__(lp.NeMoAneBridge)
    bridge._handle = 1
    bridge._retired_logged = False
    bridge._has_timings = False
    bridge._CANCEL_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
    bridge.last_timings = None
    bridge.last_token_end_sample = 0

    class FakeAneLib:
        def nemo_ane_retired(self, _h):
            return 0

        def nemo_ane_transcribe(self, _h, _ptr, _n, _pad, _beam, _cb, _ud, out_buf, cap, toks, _max_t, n_toks, *_rest):
            ctypes.memset(out_buf, 0, cap)
            raw = scenario["full_text"].encode("utf-8")
            ctypes.memmove(out_buf, raw, len(raw))
            for i, (tid, fr) in enumerate(scenario["ane_tokens"]):
                toks[i].token_id = tid
                toks[i].frame = fr
            n_toks._obj.value = len(scenario["ane_tokens"])
            return 0

        def nemo_ane_detokenize(self, _h, ids_ptr, n_ids, detok_buf, cap):
            ctypes.memset(detok_buf, 0, cap)
            key = tuple(ids_ptr[i] for i in range(n_ids))
            raw = scenario["detok_map"].get(key, "").encode("utf-8")
            ctypes.memmove(detok_buf, raw, len(raw))
            return 0

    bridge._lib = FakeAneLib()

    rec = lp.SpeechCppNeMoRecognizer.__new__(lp.SpeechCppNeMoRecognizer)
    rec._model = object()
    rec._device = "cpu"
    rec._fallback_device = "cpu"
    rec._ane = None
    rec._pad_samples = 8000
    rec._pad_s = 0.5
    rec._decoding = b"hybrid"
    rec._speech_gate = None
    rec._speech_gate_failed = True
    rec.last_decode_meta = {}

    class FakeCppLib:
        def speech_request_new(self, *_a): return 0
        def speech_request_free(self, *_a): pass
        def speech_request_set_audio(self, *_a): return 0
        def speech_request_set_string(self, *_a): return 0

        def speech_request_set_bool(self, _r, key, val):
            if key == rec._OPT_TIMESTAMPS:
                scenario["cpp_timestamps_calls"].append(int(val))
            return 0

        def speech_request_set_progress(self, *_a): return 0
        def speech_transcribe(self, *_a): return 0
        def speech_request_result(self, *_a): return 1
        def speech_result_untimed(self, *_a): return scenario["untimed"]
        def speech_result_token_count(self, *_a): return len(scenario["cpp_tokens"])

        def speech_result_token(self, _r, idx, st_p, en_p, tp_p):
            st, en, txt = scenario["cpp_tokens"][idx]
            st_p._obj.value = st
            en_p._obj.value = en
            tp_p._obj.value = txt.encode("utf-8")
            return 0

        def speech_result_text(self, *_a):
            return scenario["full_text"].encode("utf-8")

    rec._lib = FakeCppLib()
    pcm = np.zeros(lp.RATE * 2, dtype=np.float32)

    # 1. Chunk 1 (dedup_before_sample=0, prev_last_tok_sample=0) emits watermark 35520 on BOTH paths
    t1_ane = bridge.transcribe(pcm, pad_samples=8000, use_beam=2, start_sample=0, dedup_before_sample=0, prev_last_tok_sample=0, prev_ja="")
    t1_cpp = rec.decode(pcm, start_sample=0, dedup_before_sample=0, prev_last_tok_sample=0, prev_ja="")
    assert t1_ane == t1_cpp == "そうだねカートなかった"
    assert bridge.last_token_end_sample == 35520
    assert rec.last_decode_meta["last_token_end_sample"] == 35520
    assert scenario["cpp_timestamps_calls"] == [1]

    # 2. Chunk 2 (start=32800, dedup=40000, prev_last_tok=35520) -> effective_cut=36800 recovers "よねです。" on BOTH paths
    scenario["full_text"] = "カートなかったよねです。"
    scenario["ane_tokens"] = [(201, 8), (202, 10), (203, 11), (204, 12)]  # abs: 35040, 37600, 38880, 40160
    scenario["cpp_tokens"] = [
        (0.59, 0.69, "カート"),       # abs: 32800 + (0.64-0.5)*16000 = 35040
        (0.75, 0.85, "なかった"),     # abs: 32800 + (0.80-0.5)*16000 = 37600
        (0.83, 0.93, "よね"),         # abs: 32800 + (0.88-0.5)*16000 = 38880
        (0.91, 1.01, "です。"),       # abs: 32800 + (0.96-0.5)*16000 = 40160
    ]
    t2_ane = bridge.transcribe(
        pcm, pad_samples=8000, use_beam=2, start_sample=32800, dedup_before_sample=40000,
        prev_last_tok_sample=35520, prev_ja="そうだねカートなかった",
    )
    t2_cpp = rec.decode(
        pcm, start_sample=32800, dedup_before_sample=40000,
        prev_last_tok_sample=35520, prev_ja="そうだねカートなかった",
    )
    assert t2_ane == t2_cpp == "よねです。"
    assert bridge.last_token_end_sample == 40160
    assert rec.last_decode_meta["last_token_end_sample"] == 40160
    assert rec.last_decode_meta["effective_cut_sample"] == 36800

    # Strict cut without watermark (prev_last_tok_sample=None) drops "よね" and yields only "です。"
    assert rec.decode(pcm, start_sample=32800, dedup_before_sample=40000, prev_last_tok_sample=None) == "です。"

    # 3. Fallback slack when prev_last_tok_sample=0 -> effective_cut = max(32800, 40000 - 3840) = 36160
    rec.decode(pcm, start_sample=32800, dedup_before_sample=40000, prev_last_tok_sample=0, prev_ja="")
    assert rec.last_decode_meta["effective_cut_sample"] == 36160

    # 4. Legal empty when all tokens precede effective_cut (must NOT leak full_text)
    scenario["ane_tokens"] = [(201, 4)]
    scenario["cpp_tokens"] = [(0.52, 0.56, "前")]
    assert bridge.transcribe(pcm, pad_samples=8000, use_beam=2, start_sample=32800, dedup_before_sample=40000, prev_last_tok_sample=35520) == ""
    assert bridge.last_token_end_sample == 0
    assert rec.decode(pcm, start_sample=32800, dedup_before_sample=40000, prev_last_tok_sample=35520) == ""
    assert rec.last_decode_meta["last_token_end_sample"] == 0

    # Strict owned PCM window includes the lower bound and excludes the upper
    # bound, even when the native decoders emit tokens over artificial padding.
    scenario["ane_tokens"] = [(301, 4), (302, 5), (303, 6), (304, 7)]
    scenario["cpp_tokens"] = [
        (0.32, 0.32, "前"), (0.40, 0.40, "新"),
        (0.48, 0.48, "文"), (0.56, 0.56, "後"),
    ]
    scenario["detok_map"][(302, 303)] = "新文"
    scenario["full_text"] = "前新文後"
    bounds = dict(start_sample=16000, dedup_before_sample=16000, end_before_sample=18560)
    rec._pad_samples, rec._pad_s = 6400, 0.4
    assert lp._filter_tokens_by_sample_with_watermark(
        scenario["cpp_tokens"], pad_s=0.4, **bounds,
    ) == ("新文", 17280)
    assert bridge.transcribe(pcm, pad_samples=6400, use_beam=2, **bounds) == "新文"
    assert rec.decode(pcm, **bounds) == "新文"
    assert bridge.last_token_end_sample == rec.last_decode_meta["last_token_end_sample"] == 17280

    # Untimed text is not evidence inside an explicit sample window.
    scenario["ane_tokens"] = []
    scenario["untimed"] = 1
    assert lp._filter_tokens_by_sample_with_watermark([], pad_s=0.4, **bounds) == ("", 0)
    assert bridge.transcribe(pcm, pad_samples=6400, use_beam=2, **bounds) == ""
    assert rec.decode(pcm, **bounds) == ""
    assert bridge.last_token_end_sample == rec.last_decode_meta["last_token_end_sample"] == 0

    rec._pad_samples, rec._pad_s = 8000, 0.5

    # 5. Untimed fallback applies _dedup_boundary_ja and clears watermark
    scenario["untimed"] = 1
    scenario["full_text"] = "なかったよね。"
    out_untimed = rec.decode(
        pcm, start_sample=32800, dedup_before_sample=40000,
        prev_last_tok_sample=35520, prev_ja="そうだねカートなかった",
    )
    assert out_untimed == "よね。"
    assert rec.last_decode_meta["last_token_end_sample"] == 0


def test_isolated_single_char_tail_suppression_and_session_watermark_lifecycle():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from subtitle_service.app import Connection

    # 1. Predicate boundary behavior
    assert lp._is_isolated_single_char_tail("よ。", cut_reason="vad_tail", dedup_before_sample=40000) is True
    assert lp._is_isolated_single_char_tail("か。", cut_reason="vad_tail", dedup_before_sample=40000) is True
    assert lp._is_isolated_single_char_tail("い。", cut_reason="vad_tail", dedup_before_sample=40000) is True
    assert lp._is_isolated_single_char_tail("え？", cut_reason="vad_tail", dedup_before_sample=40000) is False
    assert lp._is_isolated_single_char_tail("あ！", cut_reason="vad_tail", dedup_before_sample=40000) is False
    assert lp._is_isolated_single_char_tail("車。", cut_reason="vad_tail", dedup_before_sample=40000) is False
    assert lp._is_isolated_single_char_tail("よね", cut_reason="vad_tail", dedup_before_sample=40000) is False
    assert lp._is_isolated_single_char_tail("結婚!?", cut_reason="vad_tail", dedup_before_sample=40000) is False
    assert lp._is_isolated_single_char_tail("はい。", cut_reason="vad_tail", dedup_before_sample=40000) is False
    assert lp._is_isolated_single_char_tail("よ。", cut_reason="vad_natural", dedup_before_sample=0) is False

    # 2. Full LocalSession -> Connection.emit -> FakeWs lifecycle (ANE parallel & GPU serial)
    class StubTranslator:
        last_translate_meta = {"stop_reason": "eos", "valid": True}

        @staticmethod
        def translate_draft(_tr, text_ja, cancel_event=None):
            return "草稿预览" if text_ja else ""

        @staticmethod
        def translate(_tr, text_ja, **_kw):
            mapping = {
                "いいな運んでもらえて。": "真好有人搬呢。",
                "おはよう。": "早上好。",
            }
            return mapping.get(text_ja, "")

    class FakeWs:
        def __init__(self):
            self.sent = []

        async def send_json(self, payload):
            self.sent.append(payload)

    class FakeVad:
        def accept_waveform(self, _a): pass
        def is_speech_detected(self): return False
        def empty(self): return True
        def flush(self): pass

    for use_ane_parallel in (True, False):
        decode_calls: list[dict] = []

        class WatermarkRecognizer:
            last_decode_meta = {}

            def decode(
                self,
                _samples,
                *,
                cancel_event=None,
                start_sample=0,
                dedup_before_sample=0,
                prev_last_tok_sample=None,
                prev_ja="",
                decoding_override=None,
                **_kw,
            ):
                decode_calls.append({
                    "mode": decoding_override or "final",
                    "start": start_sample,
                    "dedup": dedup_before_sample,
                    "prev_tok": prev_last_tok_sample,
                    "prev_ja": prev_ja,
                })
                if decoding_override == "greedy":
                    self.last_decode_meta = {"backend": "ane", "last_token_end_sample": 99999, "bgm_filtered": None}
                    return "いいな運んでもらえてよ。"
                if start_sample == 0:
                    self.last_decode_meta = {"backend": "ane", "last_token_end_sample": 35520, "bgm_filtered": None}
                    return "いいな運んでもらえて。"
                if dedup_before_sample == 40000:
                    self.last_decode_meta = {"backend": "ane", "last_token_end_sample": 42000, "bgm_filtered": None}
                    return "よ。"
                self.last_decode_meta = {"backend": "ane", "last_token_end_sample": 88000, "bgm_filtered": None}
                return "おはよう。"

        rec = WatermarkRecognizer()

        class StubBackend:
            uses_mlx_asr = False
            uses_speech_cpp_asr = True
            uses_gpu_scheduler = not use_ane_parallel
            uses_ane_asr = True
            ane_runtime_active = use_ane_parallel
            recognizer = rec
            translator = StubTranslator()
            asr_pool = ThreadPoolExecutor(max_workers=1)
            mt_pool = ThreadPoolExecutor(max_workers=1)
            vad_pool = ThreadPoolExecutor(max_workers=1)
            _gpu_fallback_lock = threading.Lock()
            profile = SimpleNamespace(
                asr=SimpleNamespace(max_segment_s=2.8, overlap_ms=450, vad_preroll_ms=200, vad_postroll_ms=100, draft_interval_s=0.0)
            )

        traces: list[tuple[str, dict]] = []

        async def scenario():
            b = StubBackend()
            ws = FakeWs()
            conn = Connection(ws, None)
            conn.session_id = "s-wm"
            conn.active = True
            conn.accepted = int(10.0 * lp.RATE)
            sess = lp.LocalSession(b, FakeVad(), lp._NoopSession(), conn.emit, lambda st, **f: traces.append((st, f)))

            # Chunk 1: energy_valley sets watermark=35520 and emits caption
            sess._asr_queue.append(lp._PendingAudio(1, 0, 40000, np.zeros(40000, dtype=np.float32), False, 0, "", 0, "energy_valley"))
            if use_ane_parallel:
                sess._ane_asr_ready.set()
            else:
                sess._work_ready.set()
            for _ in range(100):
                if any(m.get("type") == "caption" and m.get("text_zh") == "真好有人搬呢。" for m in ws.sent):
                    break
                await asyncio.sleep(0.01)
            assert sess._last_asr_tok_sample == 35520
            assert sess._last_ja == "いいな運んでもらえて。"

            # Draft ASR reads watermark=35520 without mutating session _last_asr_tok_sample or _last_ja
            sess._pending_draft = lp._DraftSnapshot(32800, 56000, np.zeros(23200, dtype=np.float32), 40000)
            (sess._ane_asr_ready if use_ane_parallel else sess._work_ready).set()
            for _ in range(100):
                if any(m.get("type") == "caption_delta" and m.get("text_zh") == "草稿预览" for m in ws.sent):
                    break
                await asyncio.sleep(0.01)
            assert sess._last_asr_tok_sample == 35520
            assert sess._last_ja == "いいな運んでもらえて。"

            # Chunk 2: vad_tail returns "よ。" -> suppressed -> CaptionDiscard emitted & watermark reset to 0
            sess._asr_queue.append(lp._PendingAudio(2, 32800, 62000, np.zeros(29200, dtype=np.float32), True, 40000, "", 0, "vad_tail"))
            # Chunk 3: new vad_natural starts clean with prev_tok=0, prev_ja=""
            sess._asr_queue.append(lp._PendingAudio(3, 70000, 90000, np.zeros(20000, dtype=np.float32), False, 0, "", 0, "vad_natural"))
            if use_ane_parallel:
                sess._asr_input_done = True
                sess._ane_asr_ready.set()
                await asyncio.shield(sess._cpp_asr_task)
                await asyncio.shield(sess.mt_task)
            else:
                sess._input_done = True
                sess._work_ready.set()
                await asyncio.shield(sess.mt_task)
            await sess.aclose()
            b.asr_pool.shutdown()
            b.mt_pool.shutdown()
            b.vad_pool.shutdown()
            return ws.sent

        sent_msgs = asyncio.run(scenario())
        assert [c["mode"] for c in decode_calls] == ["final", "greedy", "final", "final"]
        assert decode_calls[0]["prev_tok"] == 0 and decode_calls[0]["prev_ja"] == ""
        assert decode_calls[1]["prev_tok"] == 35520 and decode_calls[1]["prev_ja"] == "いいな運んでもらえて。"
        assert decode_calls[2]["prev_tok"] == 35520 and decode_calls[2]["prev_ja"] == "いいな運んでもらえて。"
        assert decode_calls[3]["prev_tok"] == 0 and decode_calls[3]["prev_ja"] == ""

        asr_ends = [f for st, f in traces if st == "asr_end"]
        assert asr_ends[1]["text_ja"] == ""
        assert asr_ends[1]["raw_text_ja"] == "よ。"
        assert asr_ends[1]["mt_skipped"] == "isolated_tail"

        discards = [m for m in sent_msgs if m.get("type") == "caption_discard"]
        assert len(discards) == 1 and discards[0]["reason"] == "asr_empty"
        captions = [m for m in sent_msgs if m.get("type") == "caption"]
        assert [c["text_zh"] for c in captions] == ["真好有人搬呢。", "早上好。"]

    # 3. CPU _run_cpp_asr scheduler also resets stale watermark across empty intermediate energy_valley
    cpu_calls: list[dict] = []

    class CpuRec:
        last_decode_meta = {}

        def decode(self, _samples, *, cancel_event=None, start_sample=0, dedup_before_sample=0, prev_last_tok_sample=None, prev_ja=""):
            cpu_calls.append({"start": start_sample, "dedup": dedup_before_sample, "prev_tok": prev_last_tok_sample})
            if start_sample == 0:
                self.last_decode_meta = {"backend": "speech_cpp_cpu", "last_token_end_sample": 35520}
                return "第一段。"
            if start_sample == 32800:
                self.last_decode_meta = {"backend": "speech_cpp_cpu", "last_token_end_sample": 0}
                return ""
            if start_sample == 72800:
                self.last_decode_meta = {"backend": "speech_cpp_cpu", "last_token_end_sample": 85000}
                return "よ。"
            self.last_decode_meta = {"backend": "speech_cpp_cpu", "last_token_end_sample": 100000}
            return "结束。"

    class CpuStubTranslator:
        last_translate_meta = {"stop_reason": "eos", "valid": True}

        @staticmethod
        def translate(_tr, text_ja, **_kw):
            return {"第一段。": "第一段。", "结束。": "结束。"}.get(text_ja, "")

    cpu_traces: list[tuple[str, dict]] = []

    async def cpu_scenario():
        b = type("CpuBackend", (), {
            "uses_mlx_asr": False,
            "uses_speech_cpp_asr": True,
            "uses_gpu_scheduler": False,
            "uses_ane_asr": False,
            "ane_runtime_active": False,
            "recognizer": CpuRec(),
            "translator": CpuStubTranslator(),
            "asr_pool": ThreadPoolExecutor(max_workers=1),
            "mt_pool": ThreadPoolExecutor(max_workers=1),
            "vad_pool": ThreadPoolExecutor(max_workers=1),
            "profile": SimpleNamespace(asr=SimpleNamespace(max_segment_s=2.8, overlap_ms=450, vad_preroll_ms=200, vad_postroll_ms=100, draft_interval_s=0.0)),
        })()
        ws = FakeWs()
        conn = Connection(ws, None)
        conn.session_id = "s-cpu"
        conn.active = True
        conn.accepted = int(10.0 * lp.RATE)
        sess = lp.LocalSession(b, FakeVad(), lp._NoopSession(), conn.emit, lambda st, **f: cpu_traces.append((st, f)))
        await sess._cpp_asr_queue.put(lp._PendingAudio(1, 0, 40000, np.zeros(40000, dtype=np.float32), False, 0, "", 0, "energy_valley"))
        await sess._cpp_asr_queue.put(lp._PendingAudio(2, 32800, 80000, np.zeros(47200, dtype=np.float32), True, 40000, "", 0, "energy_valley"))
        await sess._cpp_asr_queue.put(lp._PendingAudio(3, 72800, 96000, np.zeros(23200, dtype=np.float32), True, 80000, "", 0, "vad_tail"))
        await sess._cpp_asr_queue.put(lp._PendingAudio(4, 98000, 112000, np.zeros(14000, dtype=np.float32), False, 0, "", 0, "vad_natural"))
        await sess._cpp_asr_queue.put(None)
        await asyncio.shield(sess._cpp_asr_task)
        await asyncio.shield(sess.mt_task)
        await sess.aclose()
        b.asr_pool.shutdown()
        b.mt_pool.shutdown()
        b.vad_pool.shutdown()
        return ws.sent

    cpu_sent = asyncio.run(cpu_scenario())
    assert [c["prev_tok"] for c in cpu_calls] == [0, 35520, 0, 0]
    cpu_asrs = [f for st, f in cpu_traces if st == "asr_end"]
    assert cpu_asrs[2]["mt_skipped"] == "isolated_tail" and cpu_asrs[2]["text_ja"] == ""
    assert [m["text_zh"] for m in cpu_sent if m.get("type") == "caption"] == ["第一段。", "结束。"]





