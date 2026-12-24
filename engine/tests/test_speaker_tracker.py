"""P1 tests: WeSpeaker CoreML CPU bridge, SpeakerIdentityTracker, glossary/tag formatting, and receipts."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
from threading import Lock, Thread
import time
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from p0.stage8_eval.asset_receipt import model_receipt
from p0.stage8_eval.contracts import sha256_file, sha256_path_or_dir
from subtitle_service import app, local_pipeline as lp
from subtitle_service.config import MtConfig, load_settings
from subtitle_service.speaker_tracker import (
    RATE,
    SpeakerIdentityTracker,
    WeSpeakerCoreMlBridge,
    format_mt_source_ja,
    kaldi_fbank_cmn,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "protocol/v1.schema.json").read_text(encoding="utf-8"))
FIXTURE = json.loads((ROOT / "protocol/v1.fixture.json").read_text(encoding="utf-8"))
ORIGIN = "chrome-extension://" + "a" * 32
TOKEN = "fixture-token"
WESPEAKER_DIR = ROOT / ".model-cache/wespeaker"


def _unit(seed: int, *, angle_noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=256).astype(np.float32)
    if angle_noise > 0.0:
        v = v + rng.normal(scale=angle_noise, size=256).astype(np.float32)
    return v / np.linalg.norm(v)


def _orth_pair() -> tuple[np.ndarray, np.ndarray]:
    a = np.zeros(256, dtype=np.float32)
    b = np.zeros(256, dtype=np.float32)
    a[:128] = 1.0 / np.sqrt(128.0)
    b[128:] = 1.0 / np.sqrt(128.0)
    return a, b


def _blend(a: np.ndarray, b: np.ndarray, cos_a: float) -> np.ndarray:
    sin_a = float(np.sqrt(max(0.0, 1.0 - cos_a * cos_a)))
    v = cos_a * a + sin_a * b
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_kaldi_fbank_cmn_shape_min_length_and_zero_mean():
    assert kaldi_fbank_cmn(np.zeros(100, dtype=np.float32)) is None
    # T = 1 + (N - 400) // 160; N=4239 -> T=24 (None), N=4240 -> T=25
    assert kaldi_fbank_cmn(np.zeros(4239, dtype=np.float32)) is None
    rng = np.random.default_rng(0)
    wav = (rng.normal(0.0, 0.1, size=4240)).astype(np.float32)
    feats = kaldi_fbank_cmn(wav)
    assert feats is not None
    assert feats.shape == (25, 80)
    assert feats.dtype == np.float32
    np.testing.assert_allclose(np.mean(feats, axis=0), 0.0, atol=1e-5)


def test_speaker_identity_tracker_rules_and_isolation():
    a, b = _orth_pair()
    # 1. Short utterance (< sure_s=1.5s) never spawns a new speaker slot
    tr = SpeakerIdentityTracker(None)
    assert tr.identify(None, start_sample=0, end_sample=int(0.8 * RATE), embedding=a) is None
    assert tr.speaker_count == 0
    # 2. Utterance >= 1.5s establishes S01
    assert tr.identify(None, start_sample=int(1.0 * RATE), end_sample=int(3.0 * RATE), embedding=a) == "S01"
    assert tr.speaker_count == 1
    # 3. Short isolated utterance (< 1.5s) with cos >= loose_cos (0.30) returns S01 without mutating centroid
    heard_before = tr._heard[0]
    assert tr.identify(
        None, start_sample=int(5.0 * RATE), end_sample=int(5.7 * RATE), embedding=_blend(a, b, 0.45)
    ) == "S01"
    assert tr._heard[0] == heard_before
    # 4. Short continuous (< apart_s=2.2s) utterance after gap <= 0.4s stays on S01 (anti seat-hopping)
    assert tr.identify(
        None, start_sample=int(5.9 * RATE), end_sample=int(7.5 * RATE), duration_s=1.6, embedding=b
    ) == "S01"
    assert tr.speaker_count == 1
    # 5. Long continuous (>= apart_s=2.2s) orthogonal utterance splits into S02
    assert tr.identify(
        None, start_sample=int(7.6 * RATE), end_sample=int(10.1 * RATE), duration_s=2.5, embedding=b
    ) == "S02"
    assert tr.speaker_count == 2
    # 6. Similar voice (cos >= join_cos=0.60) merges into S01 even across gap
    assert tr.identify(
        None, start_sample=int(12.0 * RATE), end_sample=int(13.0 * RATE), embedding=_blend(a, b, 0.85)
    ) == "S01"
    # 7. Silence > 60s resets pool
    assert tr.identify(
        None, start_sample=int(80.0 * RATE), end_sample=int(82.0 * RATE), embedding=b
    ) == "S01"
    assert tr.speaker_count == 1
    # 8. max_speakers cap holds at 8 and 9th unrelated speaker never poisons any centroid
    tr_cap = SpeakerIdentityTracker(None, max_speakers=8)
    for i in range(8):
        vec = np.zeros(256, dtype=np.float32)
        vec[i * 20 : (i + 1) * 20] = 1.0 / np.sqrt(20.0)
        st = i * 5 * RATE
        label = tr_cap.identify(None, start_sample=st, end_sample=st + 2 * RATE, embedding=vec)
        assert label == f"S{i + 1:02d}"
    heard_snap = list(tr_cap._heard)
    sums_snap = [s.copy() for s in tr_cap._sums]
    for i in range(8, 10):
        vec = np.zeros(256, dtype=np.float32)
        vec[i * 20 : (i + 1) * 20] = 1.0 / np.sqrt(20.0)
        st = i * 5 * RATE
        label = tr_cap.identify(None, start_sample=st, end_sample=st + 2 * RATE, embedding=vec)
        assert label is not None
    assert tr_cap.speaker_count == 8
    assert tr_cap._heard == heard_snap
    for before, after in zip(sums_snap, tr_cap._sums):
        np.testing.assert_array_equal(before, after)
    # Also check continuous low-similarity 9th speaker (> apart_s) doesn't poison centroid
    vec9 = np.zeros(256, dtype=np.float32)
    vec9[200:220] = 1.0 / np.sqrt(20.0)
    assert tr_cap.identify(None, start_sample=45 * RATE + int(0.1 * RATE), end_sample=48 * RATE, duration_s=2.9, embedding=vec9) is not None
    assert tr_cap._heard == heard_snap
    for before, after in zip(sums_snap, tr_cap._sums):
        np.testing.assert_array_equal(before, after)
    # 9. Very short no-embedding cue carries continuous speaker, else None
    assert tr.identify(None, start_sample=int(82.2 * RATE), end_sample=int(82.5 * RATE)) == "S01"
    assert tr.identify(None, start_sample=int(85.0 * RATE), end_sample=int(85.3 * RATE)) is None
    # 10. Separate session trackers stay isolated
    other = SpeakerIdentityTracker(None)
    assert other.speaker_count == 0
    assert tr.speaker_count == 1


def test_format_mt_source_ja_and_clean_output():
    glossary = {
        "本": "书",
        "本を注文": "订书",
        "日本群島地点": "日本群岛地点",
        "税込み": "含税",
        "未使用": "不应出现",
    }
    assert format_mt_source_ja("おはよう", speaker="S01", pass_speaker=False, glossary=glossary) == "おはよう"
    assert format_mt_source_ja("おはよう", speaker="S01", pass_speaker=True, glossary=glossary) == "[S01] おはよう"
    formatted = format_mt_source_ja(
        "日本群島地点の本を注文したい、税込みですか",
        speaker="S02",
        pass_speaker=True,
        glossary=glossary,
        max_glossary_hits=3,
    )
    # Longest-first dedup: "本" must be suppressed because "本を注文" already matched.
    assert formatted == (
        "[S02] 日本群島地点の本を注文したい、税込みですか\n"
        "（术语：日本群島地点=日本群岛地点，本を注文=订书，税込み=含税）"
    )
    assert lp.Qwen3Translator._clean_output("[S01] 你好啊") == "你好啊"
    assert lp.Qwen3Translator._clean_output("[S01] 第一句\n[S02] 第二句") == "第一句\n第二句"
    assert lp.Qwen3Translator._clean_output("我想订书（术语：本を注文=订书）") == "我想订书"
    assert lp.Qwen3Translator._clean_output("我想订书（术语：本を注文") == "我想订书"
    assert lp.Qwen3Translator._clean_output('"[S01] 你好啊"') == "你好啊"
    assert lp.Qwen3Translator._clean_output('"[S01] 你好') == "你好"
    assert lp.Qwen3Translator._clean_output("你好 [S02] 世界") == "你好 世界"
    assert lp.Qwen3Translator._clean_output("我想订书(术语:本を注文=订书)") == "我想订书"
    assert lp.Qwen3Translator._clean_output("我想订书（术语", streaming=True) == "我想订书"
    assert lp.Qwen3Translator._clean_output("我想订书（术", streaming=True) == "我想订书"
    assert lp.Qwen3Translator._clean_output("我想订书（", streaming=True) == "我想订书"
    assert lp.Qwen3Translator._clean_output("我想订书 [S", streaming=True) == "我想订书"
    assert lp.Qwen3Translator._clean_output("我想订书 [S01", streaming=True) == "我想订书"
    assert lp.Qwen3Translator._clean_output("我想订书（术语：本", streaming=True) == "我想订书"
    assert lp.Qwen3Translator._clean_output("<think>hmm</think>[S02] 明白了") == "明白了"


def test_qwen3_run_cached_prompt_real_on_delta_strips_partial_tags():
    pieces = ["[S", "01", "] ", "我想", "订书", "。", "（术", "语：", "本=", "书）"]
    eos_id = 999

    class FakeMx:
        int32 = np.int32

        @staticmethod
        def array(vals, dtype=None):
            return np.asarray(vals, dtype=dtype or np.int32)

    class FakeTokenizer:
        def encode(self, _text, add_special_tokens=False):
            return [1, 2, 3]

        def decode(self, token_ids):
            return "".join(pieces[i] for i in token_ids if 0 <= i < len(pieces))

    tr = object.__new__(lp.Qwen3Translator)
    tr._mx = FakeMx()
    tr.model = object()
    tr.tokenizer = FakeTokenizer()
    tr.sampler = None
    tr.logits_processors = []
    tr._eos_ids = {eos_id}
    tr._prompt_cache = [SimpleNamespace(offset=0)]
    tr._cache_tokens = []
    tr._reset_cache = lambda: None
    tr._restore_kv_to_checkpoint = lambda *_a: None
    tr._generate_step = lambda *_a, **_kw: iter([(i, None) for i in range(len(pieces))] + [(eos_id, None)])
    tr.last_translate_meta = {}

    deltas: list[str] = []
    final = tr._run_cached_prompt("dummy", keep_kv=False, on_delta=deltas.append)
    assert final == "我想订书。"
    assert deltas, "expected real on_delta callbacks"
    for d in deltas:
        assert "[S" not in d and "（" not in d and "术" not in d and "语" not in d


@pytest.mark.parametrize(
    ("pass_speaker", "has_glossary", "expect_spk", "expect_glo"),
    [
        (False, False, False, False),
        (True, False, True, False),
        (False, True, False, True),
        (True, True, True, True),
    ],
)
def test_qwen3_system_prompt_rules_without_class_mutation(monkeypatch, pass_speaker, has_glossary, expect_spk, expect_glo):
    import sys
    import types

    orig_cls_prompt = lp.Qwen3Translator.SYSTEM_PROMPT

    class DummyTokenizer:
        eos_token_ids = {1}
        vocab_size = 4

        def decode(self, ids, skip_special_tokens=False):
            return "a"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return "PREFIX<<<SPLIT_HERE>>>SUFFIX"

        def encode(self, s, add_special_tokens=False):
            return [1, 2]

    cache_limits: list[int] = []
    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")
    fake_core.int32 = np.int32
    fake_core.array = lambda v, dtype=None: np.asarray(v, dtype=dtype or np.int32)
    fake_core.synchronize = lambda: None
    fake_core.set_cache_limit = cache_limits.append
    fake_mlx.core = fake_core

    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.generate = lambda *a, **kw: ""
    fake_mlx_lm.load = lambda *a, **kw: (object(), DummyTokenizer())
    fake_mlx_lm_gen = types.ModuleType("mlx_lm.generate")
    fake_mlx_lm_gen.generate_step = lambda *a, **kw: iter([])
    fake_models = types.ModuleType("mlx_lm.models")
    fake_cache = types.ModuleType("mlx_lm.models.cache")
    fake_cache.make_prompt_cache = lambda _m: [SimpleNamespace(offset=0)]
    fake_cache.trim_prompt_cache = lambda *_a: None
    fake_sample = types.ModuleType("mlx_lm.sample_utils")
    fake_sample.make_logits_processors = lambda **_kw: []
    fake_sample.make_sampler = lambda **_kw: None

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.generate", fake_mlx_lm_gen)
    monkeypatch.setitem(sys.modules, "mlx_lm.models", fake_models)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", fake_cache)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample)

    tr = lp.Qwen3Translator("dummy", pass_speaker=pass_speaker, has_glossary=has_glossary)
    assert cache_limits == [lp.Qwen3Translator.CACHE_LIMIT_BYTES]
    assert lp.Qwen3Translator.SYSTEM_PROMPT == orig_cls_prompt
    assert (lp.Qwen3Translator.SPEAKER_PROMPT_RULE in tr.SYSTEM_PROMPT) is expect_spk
    assert (lp.Qwen3Translator.GLOSSARY_PROMPT_RULE in tr.SYSTEM_PROMPT) is expect_glo


def test_mt_config_speaker_and_glossary_validation():
    rev = "a" * 40
    cfg = MtConfig(type="hy_mt3_mlx", model_revision=rev, pass_speaker=True, glossary={"本を注文": "订书"})
    assert cfg.pass_speaker is True
    assert cfg.glossary == {"本を注文": "订书"}

    with pytest.raises(ValueError, match="hy_mt2_mlx"):
        MtConfig(type="hy_mt2_mlx", model_revision=rev, pass_speaker=True)
    with pytest.raises(ValueError, match="hy_mt2_mlx"):
        MtConfig(type="hy_mt2_mlx", model_revision=rev, glossary={"本": "书"})
    with pytest.raises(ValueError, match="non-empty"):
        MtConfig(type="hy_mt3_mlx", model_revision=rev, glossary={"": "空"})
    with pytest.raises(ValueError, match="non-empty"):
        MtConfig(type="hy_mt3_mlx", model_revision=rev, glossary={"   ": "空"})
    with pytest.raises(ValueError, match="newlines"):
        MtConfig(type="hy_mt3_mlx", model_revision=rev, glossary={"a\nb": "c"})
    with pytest.raises(ValueError, match="parentheses"):
        MtConfig(type="hy_mt3_mlx", model_revision=rev, glossary={"a": "b）c"})
    with pytest.raises(ValueError, match="parentheses"):
        MtConfig(type="hy_mt3_mlx", model_revision=rev, glossary={"a)b": "c"})
    with pytest.raises(ValueError, match="at most 200"):
        MtConfig(type="hy_mt3_mlx", model_revision=rev, glossary={f"k{i}": f"v{i}" for i in range(201)})


@pytest.mark.parametrize("speaker_fails", [False, True])
def test_speaker_tracker_and_tag_strip_websocket(tmp_path, speaker_fails):
    toml = tmp_path / "profiles.toml"
    toml.write_text(
        f'''schema_version = 1
default_profile_id = "reazon-hy"
cache_root = "."
[server]
port = 18765
allowed_origin = "{ORIGIN}"
[profiles.reazon-hy]
label = "fixture"
type = "local_pipeline"
enabled = true
[profiles.reazon-hy.asr]
type = "reazon_sherpa"
model_revision = "{"0" * 40}"
[profiles.reazon-hy.mt]
type = "hy_mt3_mlx"
model_revision = "{"1" * 40}"
pass_speaker = true
glossary = {{ "本を注文" = "订书" }}
''',
        encoding="utf-8",
    )
    config = load_settings(toml)
    a, b = _orth_pair()
    seen_mt_inputs = []
    traces = []
    call_idx = 0

    class FakeSpeakerBridge:
        def embed_pcm(self, _pcm):
            nonlocal call_idx
            call_idx += 1
            if speaker_fails:
                raise RuntimeError("speaker coreml failure")
            return a if call_idx == 1 else b

    class Recognizer:
        last_decode_meta = {}

        def decode(self, pcm, *, start_sample=0, **kwargs):
            self.last_decode_meta = {"backend": "ane", "first_token_sample": start_sample, "last_token_end_sample": start_sample + len(pcm)}
            return "本を注文したいです。" if start_sample == 0 else "かしこまりました。"

    class Translator:
        last_translate_meta = {"stop_reason": "eos", "valid": True}

        def translate_draft(self, session, text, **kwargs):
            return ""

        def translate(self, session, text, *, on_delta, **kwargs):
            seen_mt_inputs.append(text)
            if "本を注文" in text:
                raw_partial = "[S01] 我想订书（术语：本を注文"
                raw_final = "[S01] 我想订书。（术语：本を注文=订书）"
            else:
                raw_partial = "[S02] 明白"
                raw_final = "[S02] 明白了。"
            on_delta(lp.Qwen3Translator._clean_output(raw_partial))
            return lp.Qwen3Translator._clean_output(raw_final)

    class Backend:
        uses_ane_asr = ane_runtime_active = uses_speech_cpp_asr = True
        uses_mlx_asr = uses_gpu_scheduler = False
        _gpu_fallback_lock = Lock()
        profile = config.profiles["reazon-hy"]
        recognizer = Recognizer()
        translator = Translator()
        speaker_bridge = FakeSpeakerBridge()

        async def warmup(self):
            pass

        async def available(self):
            return True

        async def aclose(self):
            pass

        async def open(self, emit, *, record=None):
            def rec_cb(stage, **kw):
                traces.append((stage, kw))
                if record is not None:
                    record(stage, **kw)

            session = lp.LocalSession(self, object(), lp._NoopSession(), emit, rec_cb)
            step = 0

            def push(frame):
                nonlocal step
                step += 1
                if step == 10:
                    return [lp._EmittedChunk(0, np.full(32000, 0.1, dtype=np.float32), 0, "vad_natural")]
                if step == 25:
                    return [lp._EmittedChunk(48000, np.full(32000, 0.1, dtype=np.float32), 0, "vad_natural")]
                return []

            session.segmenter.push = push
            return session

    # Wait to emit chunk 2: send enough samples to satisfy gateway accepted watermark (80000).
    # Use 25 frames of 3200 samples (80000 total).
    frames = [np.full(3200, 500, dtype="<i2").tobytes() for _ in range(25)]

    async def run(port: int):
        uri = f"ws://127.0.0.1:{port}/v1/captions"
        async with asyncio.timeout(5), connect(uri, origin=ORIGIN, proxy=None) as ws:
            await ws.send(json.dumps(FIXTURE["start"]))
            ready = json.loads(await ws.recv())
            assert ready["type"] == "ready"
            for fr in frames:
                await ws.send(fr)
            await ws.send(json.dumps(FIXTURE["finish"]))
            msgs = []
            while True:
                m = json.loads(await ws.recv())
                jsonschema.validate(m, SCHEMA)
                msgs.append(m)
                if m["type"] == "finished":
                    with pytest.raises(ConnectionClosed):
                        await ws.recv()
                    return ready["session_id"], msgs

    backend = Backend()
    with (
        ThreadPoolExecutor(max_workers=1) as backend.asr_pool,
        ThreadPoolExecutor(max_workers=1) as backend.mt_pool,
        ThreadPoolExecutor(max_workers=1) as backend.vad_pool,
        socket.socket() as listener,
    ):
        listener.bind(("127.0.0.1", 0))
        config.server.port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(
                app.create_app(config, TOKEN, {"reazon-hy": backend}),
                log_level="error",
                ws="websockets-sansio",
            )
        )
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 3
            while not server.started:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            sid, msgs = asyncio.run(run(config.server.port))
        finally:
            server.should_exit = True
            thread.join(4)
            assert not thread.is_alive()

    cues = [m for m in msgs if m["type"] in ("caption_delta", "caption", "caption_discard")]
    assert all(m["session_id"] == sid for m in cues)
    assert [(m["type"], m["text_zh"], m["seq"]) for m in cues] == [
        ("caption_delta", "我想订书", 1),
        ("caption", "我想订书。", 1),
        ("caption_delta", "明白", 2),
        ("caption", "明白了。", 2),
    ]
    if speaker_fails:
        assert seen_mt_inputs == ["本を注文したいです。\n（术语：本を注文=订书）", "かしこまりました。"]
    else:
        assert seen_mt_inputs == ["[S01] 本を注文したいです。\n（术语：本を注文=订书）", "[S02] かしこまりました。"]
    mt_starts = [kw for st, kw in traces if st == "mt_start"]
    assert [m["speaker"] for m in mt_starts] == ([None, None] if speaker_fails else ["S01", "S02"])


def test_asset_receipt_verifies_and_detects_wespeaker_tampering(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    revision = "a" * 40

    def asset(rel: str, data: bytes) -> dict:
        p = cache / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return {"path": str(p), "sha256": sha256_file(p)}

    vad = asset("reazonspeech-assets/silero_vad.onnx", b"fixture-vad")
    monkeypatch.setattr(lp, "VAD_SHA", vad["sha256"])
    gguf = asset("speech-cpp/nemo.gguf", b"fixture-gguf")
    asset("speech-cpp/libspeech.4.dylib", b"fixture-speech")
    (cache / "speech-cpp/libspeech.dylib").symlink_to("libspeech.4.dylib")
    ane_dylib = asset("nemo-ane/libnemo_ane.dylib", b"fixture-ane")
    asr_assets = [gguf]
    for bucket in lp.NeMoAneBridge._ANE_BUCKETS:
        asset(f"nemo-ane/{bucket}/weights/weight.bin", bucket.encode())
        p = cache / "nemo-ane" / bucket
        asr_assets.append({"path": str(p), "sha256": sha256_path_or_dir(p)})
    spk_dylib = asset("wespeaker/libspeaker_coreml.dylib", b"fixture-spk-dylib")
    asset("wespeaker/speaker.mlmodelc/coremldata.bin", b"fixture-spk-model")
    spk_dir = cache / "wespeaker/speaker.mlmodelc"
    spk_dir_sha = sha256_path_or_dir(spk_dir)
    mt_prefix = f"hub/models--Xylolabs--Hy-MT3-1.8B-MLX-8bit/snapshots/{revision}"
    weight = asset(f"{mt_prefix}/model.safetensors", b"fixture-mt")
    tok = asset(f"{mt_prefix}/tokenizer.json", b"fixture-tok")
    tpl = asset(f"{mt_prefix}/chat_template.jinja", b"fixture-tpl")
    asset(f"{mt_prefix}/config.json", b"fixture-cfg")

    prof = tmp_path / "profiles.toml"
    prof.write_text(
        f'''schema_version = 1
default_profile_id = "m1-pro-nemo-hymt3"
cache_root = "{cache}"
[server]
allowed_origin = "{ORIGIN}"
[profiles.m1-pro-nemo-hymt3]
type = "local_pipeline"
label = "fixture"
[profiles.m1-pro-nemo-hymt3.asr]
type = "speech_cpp_nemo"
device = "ane"
model_file = "nemo.gguf"
[profiles.m1-pro-nemo-hymt3.mt]
type = "hy_mt3_mlx"
model_revision = "{revision}"
pass_speaker = true
''',
        encoding="utf-8",
    )
    manifest = {
        "run_id": "spk-test",
        "bundle": {"native_sha256": ane_dylib["sha256"]},
        "roles": {
            "asr_primary": "nemo-baseline",
            "asr_gpu_fallback": "nemo-baseline",
            "mt": "mt",
            "speaker": "wespeaker",
        },
        "models": [
            {
                "key": "nemo-baseline",
                "tokenizer_sha256": gguf["sha256"],
                "artifacts": asr_assets,
            },
            {
                "key": "mt",
                "revision": revision,
                "repository": "Xylolabs/Hy-MT3-1.8B-MLX-8bit",
                "artifacts": [weight],
                "tokenizer_sha256": tok["sha256"],
                "template_sha256": tpl["sha256"],
            },
            {
                "key": "wespeaker",
                "artifacts": [
                    {"path": str(spk_dir), "sha256": spk_dir_sha},
                    spk_dylib,
                ],
            },
        ],
    }
    ok = model_receipt(manifest, prof, "m1-pro-nemo-hymt3")
    assert ok["status"] == "VERIFIED", ok.get("reason")
    assert ok["speaker_directory"] == "wespeaker"
    assert ok["native"]["libspeaker_coreml.dylib"] == spk_dylib["sha256"]

    # 1. Tampering with speaker.mlmodelc must BLOCK receipt verification.
    orig_model = (spk_dir / "coremldata.bin").read_bytes()
    (spk_dir / "coremldata.bin").write_bytes(b"tampered")
    bad_model = model_receipt(manifest, prof, "m1-pro-nemo-hymt3")
    assert bad_model["status"] == "BLOCKED"
    (spk_dir / "coremldata.bin").write_bytes(orig_model)

    # 2. Tampering with libspeaker_coreml.dylib must BLOCK receipt verification.
    dylib_path = cache / "wespeaker/libspeaker_coreml.dylib"
    orig_dylib = dylib_path.read_bytes()
    dylib_path.write_bytes(b"tampered-dylib")
    bad_dylib = model_receipt(manifest, prof, "m1-pro-nemo-hymt3")
    assert bad_dylib["status"] == "BLOCKED"
    dylib_path.write_bytes(orig_dylib)

    # 3. Manifest requiring roles.speaker while profile has pass_speaker=false must BLOCK.
    prof_off = tmp_path / "profiles_off.toml"
    prof_off.write_text(prof.read_text(encoding="utf-8").replace("pass_speaker = true", "pass_speaker = false"), encoding="utf-8")
    bad_missing_spk = model_receipt(manifest, prof_off, "m1-pro-nemo-hymt3")
    assert bad_missing_spk["status"] == "BLOCKED"

    # 4. Profile with pass_speaker=true while manifest lacks roles.speaker must BLOCK.
    manifest_no_spk = json.loads(json.dumps(manifest))
    manifest_no_spk["roles"].pop("speaker")
    bad_extra_spk = model_receipt(manifest_no_spk, prof, "m1-pro-nemo-hymt3")
    assert bad_extra_spk["status"] == "BLOCKED"


@pytest.mark.skipif(not WeSpeakerCoreMlBridge.is_ready(WESPEAKER_DIR), reason="wespeaker assets not built")
def test_native_wespeaker_fbank_parity_and_embedding_norm():
    bridge = WeSpeakerCoreMlBridge(WESPEAKER_DIR)
    try:
        assert bridge.fbank(np.zeros(4239, dtype=np.float32)) is None
        assert bridge.embed_pcm(np.zeros(4239, dtype=np.float32)) is None
        nan_pcm = np.zeros(int(1.0 * RATE), dtype=np.float32)
        nan_pcm[100] = np.nan
        with pytest.raises(RuntimeError, match="rc=-3"):
            bridge.fbank(nan_pcm)
        with pytest.raises(RuntimeError, match="rc=-3"):
            bridge.embed_pcm(nan_pcm)
        rng = np.random.default_rng(42)
        pcm = rng.normal(0.0, 0.1, size=int(2.0 * RATE)).astype(np.float32)
        ref = kaldi_fbank_cmn(pcm)
        got = bridge.fbank(pcm)
        assert ref is not None and got is not None
        assert got.shape == ref.shape
        max_diff = float(np.max(np.abs(got - ref)))
        cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
        assert max_diff < 1e-3, f"max_diff={max_diff}"
        assert cos > 0.9999, f"cos={cos}"

        emb_f = bridge.embed_fbank(ref)
        emb_p = bridge.embed_pcm(pcm)
        assert emb_p is not None
        assert emb_f.shape == emb_p.shape == (256,)
        assert abs(float(np.linalg.norm(emb_p)) - 1.0) < 1e-4
        emb_cos = float(np.dot(emb_f, emb_p) / (np.linalg.norm(emb_f) * np.linalg.norm(emb_p)))
        assert emb_cos > 0.9999, f"emb_cos={emb_cos}"
    finally:
        bridge.close()
        bridge.close()  # idempotent

