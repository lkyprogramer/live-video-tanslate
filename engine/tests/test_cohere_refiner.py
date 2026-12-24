"""Tests for C03 Cohere 2.0-q4 (FP16) async long-window refiner integration."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from p0.stage8_eval.asset_receipt import model_receipt
from subtitle_service import config as cfg_mod, local_pipeline as lp
from subtitle_service.app import Connection
from subtitle_service.backend import Caption
from subtitle_service.cohere_asr import mlx_model as cohere_mlx
from subtitle_service.cohere_asr.refiner import (
    REQUIRED_SNAPSHOT_FILES,
    CohereLongWindowRefiner,
    RefinerResult,
    RefinerWindowAccumulator,
    quant_cache_filename,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_digest(directory: Path) -> str:
    entries = []
    for child in sorted(directory.rglob("*")):
        if child.is_file():
            entries.append(
                {
                    "path": child.relative_to(directory).as_posix(),
                    "size": child.stat().st_size,
                    "sha256": _sha256_file(child),
                }
            )
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_refiner_config_validation():
    rev = "e" * 40
    rc = cfg_mod.RefinerConfig(model_revision=rev)
    assert rc.type == "cohere_2_0_mlx"
    assert rc.enabled is False
    assert rc.quant_mode == "q4"
    assert rc.compute_dtype == "float16"
    assert rc.min_window_s == 8.0
    assert rc.max_window_s == 16.0

    with pytest.raises(ValueError, match="min_window_s"):
        cfg_mod.RefinerConfig(model_revision=rev, min_window_s=18.0, max_window_s=12.0)

    with pytest.raises(ValueError):
        cfg_mod.RefinerConfig(model_revision=rev, quant_mode="q8")  # type: ignore[arg-type]

    prof = cfg_mod.LocalProfile(
        type="local_pipeline",
        label="test",
        asr=cfg_mod.AsrConfig(type="speech_cpp_nemo", model_file="nemo.gguf"),
        mt=cfg_mod.MtConfig(type="hy_mt3_mlx", model_revision="a" * 40),
    )
    assert prof.refiner is None


def test_refiner_window_accumulator_bounds_and_flush():
    acc = RefinerWindowAccumulator(min_window_s=8.0, max_window_s=10.0, force_min_s=2.0)
    sr = 16000
    # 4s + 3s = 7s < 8s -> not ready
    acc.append(1, 0, 4 * sr, "甲。", np.ones(4 * sr, dtype=np.float32))
    acc.append(2, 4 * sr, 7 * sr, "乙。", np.ones(3 * sr, dtype=np.float32) * 2)
    assert acc.pop_ready() is None

    # +5s -> 12s exceeds max_window_s=10s, oldest (4s) evicted -> 8s ready!
    acc.append(3, 7 * sr, 12 * sr, "丙。", np.ones(5 * sr, dtype=np.float32) * 3)
    win = acc.pop_ready()
    assert win is not None
    assert win.window_id == 1
    assert win.segment_ids == (2, 3)
    assert win.start_sample == 4 * sr
    assert win.end_sample == 12 * sr
    assert win.nemo_ja == "乙。丙。"
    assert win.samples.size == 8 * sr

    # Force flush with 3s audio
    acc.append(4, 12 * sr, 15 * sr, "丁。", np.ones(3 * sr, dtype=np.float32))
    assert acc.pop_ready(force=False) is None
    win2 = acc.pop_ready(force=True)
    assert win2 is not None
    assert win2.window_id == 2
    assert win2.segment_ids == (4,)

    # Backward seek resets previous buffer cleanly
    acc.append(5, 20 * sr, 23 * sr, "前。", np.ones(3 * sr, dtype=np.float32))
    acc.append(6, 5 * sr, 8 * sr, "新。", np.ones(3 * sr, dtype=np.float32))
    win3 = acc.pop_ready(force=True)
    assert win3 is not None
    assert win3.segment_ids == (6,)
    assert win3.start_sample == 5 * sr

    # Invalid force_min_s > max_window_s raises ValueError
    with pytest.raises(ValueError, match="force_min_s"):
        RefinerWindowAccumulator(min_window_s=4.0, max_window_s=8.0, force_min_s=9.0)

    # Partial overlap backward resets previous buffer cleanly
    acc.append(7, 10 * sr, 13 * sr, "旧。", np.ones(3 * sr, dtype=np.float32))
    acc.append(8, 12 * sr, 15 * sr, "重。", np.ones(3 * sr, dtype=np.float32))
    win4 = acc.pop_ready(force=True)
    assert win4 is not None
    assert win4.segment_ids == (8,)
    assert win4.start_sample == 12 * sr

    # Too-short waveform (< 160 samples) rejected cleanly as status="error"
    fake_ref = object.__new__(CohereLongWindowRefiner)
    fake_ref._closed = False
    fake_ref.model = object()
    short_res = fake_ref.refine(np.zeros(80, dtype=np.float32))
    assert short_res.status == "error"
    assert short_res.error == "waveform_too_short"


def test_greedy_decode_cancellation_returns_none_distinct_from_empty():
    mx = pytest.importorskip("mlx.core")

    class _DummyModel:
        init_kv_cache_len = 8
        eos_token_id = 99
        _offsets = [mx.array(i, dtype=mx.int32) for i in range(16)]

        def __init__(self, cancel_on_step: int | None):
            self._cancel_on_step = cancel_on_step
            self._event = threading.Event()
            self._steps = 0

        def _get_prompt_array(self, ids):
            return mx.array(ids, dtype=mx.int32)

        def _get_compiled_prefill(self, prompt_len, cache_len):
            def _pf(prompt, *kv):
                return (mx.array(42, dtype=mx.int32), mx.zeros((1,), dtype=mx.int32))

            return _pf

        def _get_compiled_dec_step(self, cache_len):
            def _step(tok, off, *state):
                self._steps += 1
                if self._cancel_on_step is not None and self._steps >= self._cancel_on_step:
                    self._event.set()
                return (mx.array(43, dtype=mx.int32), mx.zeros((1,), dtype=mx.int32))

            return _step

        greedy_decode = cohere_mlx.CohereAsrV2MLXModel.greedy_decode

    # Cancelled before prefill
    m0 = _DummyModel(cancel_on_step=None)
    pre_cancelled = threading.Event()
    pre_cancelled.set()
    assert m0.greedy_decode([1, 2], [(mx.zeros((1,)), mx.zeros((1,)))], max_new_tokens=4, cancel_event=pre_cancelled) is None

    # Cancelled mid-decode
    m1 = _DummyModel(cancel_on_step=2)
    assert m1.greedy_decode([1, 2], [(mx.zeros((1,)), mx.zeros((1,)))], max_new_tokens=5, cancel_event=m1._event) is None

    # Completed normally (returns list including prompt + generated tokens)
    m2 = _DummyModel(cancel_on_step=None)
    out = m2.greedy_decode([1, 2], [(mx.zeros((1,)), mx.zeros((1,)))], max_new_tokens=2, cancel_event=m2._event)
    assert out == [1, 2, 42, 43]


def test_local_session_refiner_mt_pool_affinity_preemption_and_ws_terminals():
    """Verify real LocalSession runs refiner on mt_pool, preempts via per-job Event, and keeps WS seq invariants."""

    async def _run():
        mt_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-mt")
        asr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-asr")
        vad_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-vad")

        mt_threads: list[str] = []
        refiner_threads: list[str] = []
        refiner_events: list[threading.Event] = []
        first_refiner_started = threading.Event()
        first_refiner_cancelled = threading.Event()
        ws_sent: list[dict] = []
        trace: list[dict] = []

        class _FakeWs:
            async def send_json(self, payload):
                ws_sent.append(payload)

        conn = Connection(_FakeWs(), None)
        conn.session_id = "sess-c03"
        conn.active = True
        conn.accepted = 16000 * 30

        class _FakeTranslator:
            def __init__(self):
                self.last_translate_meta = {}

            def new_session(self):
                return SimpleNamespace(close=lambda: None)

            def translate(self, session, text_ja, *, cancel_event=None, start_sample=0, end_sample=0, on_delta=None, auto_commit=False):
                mt_threads.append(threading.current_thread().name)
                if on_delta is not None:
                    on_delta("译")
                self.last_translate_meta = {"stop_reason": "eos", "valid": True}
                return "译文"

            def commit_pending(self, pending=None):
                return True

            def rollback_pending(self):
                return None

        class _FakeRefiner:
            def refine(self, samples, *, cancel_event=None, max_new_tokens=256):
                refiner_threads.append(threading.current_thread().name)
                refiner_events.append(cancel_event)
                if len(refiner_events) == 1:
                    first_refiner_started.set()
                    # Wait until preempted by the next real ASR segment
                    if cancel_event.wait(timeout=3.0):
                        first_refiner_cancelled.set()
                        return RefinerResult("cancelled", "", 1.0, 1.0, 2.0, 0)
                    return RefinerResult("ok", "不应提交", 1.0, 1.0, 2.0, 3)
                return RefinerResult("ok", "精校结果。", 1.0, 2.0, 3.0, 4)

        class _FakeRecognizer:
            ane_active = True

            def __init__(self):
                self.last_decode_meta = {}
                self.calls = 0

            def decode(self, samples, **kwargs):
                self.calls += 1
                self.last_decode_meta = {"asr_backend": "ane"}
                return f"発話{self.calls}。"

        class _FakeVad:
            def is_speech_detected(self):
                return False

            def accept_waveform(self, arr):
                pass

            def empty(self):
                return True

        backend = SimpleNamespace(
            profile=SimpleNamespace(
                asr=SimpleNamespace(
                    max_segment_s=2.8,
                    overlap_ms=450,
                    vad_preroll_ms=200,
                    vad_postroll_ms=100,
                    draft_interval_s=0.0,
                    verify_empty_overlap=False,
                ),
                mt=SimpleNamespace(type="hy_mt3_mlx", pass_speaker=False, glossary={}),
                refiner=SimpleNamespace(min_window_s=4.0, max_window_s=8.0),
            ),
            uses_mlx_asr=False,
            uses_speech_cpp_asr=True,
            uses_ane_asr=True,
            uses_gpu_scheduler=False,
            ane_runtime_active=True,
            _gpu_fallback_lock=threading.Lock(),
            vad_pool=vad_pool,
            asr_pool=asr_pool,
            mt_pool=mt_pool,
            recognizer=_FakeRecognizer(),
            translator=_FakeTranslator(),
            refiner=_FakeRefiner(),
        )

        def _rec(stage, **fields):
            trace.append({"stage": stage, **fields})

        session = lp.LocalSession(backend, _FakeVad(), backend.translator.new_session(), conn.emit, _rec)
        try:
            sr = 16000
            # Segment 1 (4.5s) fills min_window_s=4.0 -> schedules MT, then refiner #1 starts on mt_pool.
            seg1 = lp._PendingAudio(
                segment_id=1,
                start_sample=0,
                end_sample=int(4.5 * sr),
                samples=np.ones(int(4.5 * sr), dtype=np.float32) * 0.05,
                cut_reason="vad_natural",
            )
            session._asr_queue.append(seg1)
            session._ane_asr_ready.set()

            assert await asyncio.to_thread(first_refiner_started.wait, 3.0)

            # While refiner #1 is in-flight, push Segment 2 (4.5s) -> must preempt refiner #1 and finish MT first.
            seg2 = lp._PendingAudio(
                segment_id=2,
                start_sample=int(4.5 * sr),
                end_sample=int(9.0 * sr),
                samples=np.ones(int(4.5 * sr), dtype=np.float32) * 0.05,
                cut_reason="vad_natural",
            )
            session._asr_queue.append(seg2)
            session._ane_asr_ready.set()

            assert await asyncio.to_thread(first_refiner_cancelled.wait, 3.0)

            # Finish session so tail/window #2 runs cleanly on idle mt_pool
            session._asr_input_done = True
            session._ane_asr_ready.set()
            await asyncio.wait_for(asyncio.gather(session._cpp_asr_task, session.mt_task), timeout=5.0)
        finally:
            await session.aclose()
            mt_pool.shutdown()
            asr_pool.shutdown()
            vad_pool.shutdown()

        # Thread affinity: both MT and refiner ran strictly on mt_pool thread.
        assert not conn.failure.done(), conn.failure.result()
        assert mt_threads and refiner_threads
        assert set(mt_threads) == set(refiner_threads)
        assert all(name.startswith("test-mt") for name in refiner_threads)

        # Per-job cancel events are distinct and never reused/cleared.
        assert len(refiner_events) == 2
        assert refiner_events[0] is not refiner_events[1]
        assert refiner_events[0].is_set() is True
        assert refiner_events[1].is_set() is False

        # Refiner #1 emitted refiner_cancelled (NOT ok); refiner #2 emitted refiner_end(ok).
        cancelled_rows = [r for r in trace if r["stage"] == "refiner_cancelled"]
        end_rows = [r for r in trace if r["stage"] == "refiner_end"]
        assert len(cancelled_rows) == 1
        assert cancelled_rows[0]["window_id"] == 1
        assert len(end_rows) == 1
        assert end_rows[0]["window_id"] == 2
        assert end_rows[0]["status"] == "ok"
        assert end_rows[0]["cohere_ja"] == "精校结果。"

        # WebSocket terminal invariant: unique monotonic seq, one caption per delivered cue.
        finals = [m for m in ws_sent if m["type"] in ("caption", "caption_discard")]
        seqs = [m["seq"] for m in finals]
        assert seqs == [1, 2]
        assert all(m["type"] == "caption" for m in finals)
        assert any(m["type"] == "caption_delta" and m["seq"] == 1 for m in ws_sent)
        assert any(m["type"] == "caption_delta" and m["seq"] == 2 for m in ws_sent)

    asyncio.run(_run())


def test_asset_receipt_verifies_and_detects_refiner_tampering(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    speech_dir = cache / "speech-cpp"
    ane_dir = cache / "nemo-ane"
    vad_path = cache / "reazonspeech-assets/silero_vad.onnx"
    mt_rev = "9" * 40
    mt_dir = cache / f"hub/models--Xylolabs--Hy-MT3-1.8B-MLX-8bit/snapshots/{mt_rev}"
    ref_rev = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
    ref_dir = cache / f"cohere-asr/models--CohereLabs--cohere-transcribe-2.0/snapshots/{ref_rev}"
    ref_quant_dir = cache / "cohere-asr/quantized"

    for d in (speech_dir, ane_dir, vad_path.parent, mt_dir, ref_dir, ref_quant_dir):
        d.mkdir(parents=True, exist_ok=True)

    vad_bytes = b"fake-vad"
    monkeypatch.setattr(lp, "VAD_SHA", hashlib.sha256(vad_bytes).hexdigest())
    vad_path.write_bytes(vad_bytes)
    (speech_dir / "libspeech.dylib").write_bytes(b"libspeech")
    asr_gguf = speech_dir / "reazonspeech-nemo-619M-v2-Q8_0.gguf"
    asr_gguf.write_bytes(b"gguf")
    (ane_dir / "libnemo_ane.dylib").write_bytes(b"libane")
    buckets = {}
    for b in lp.NeMoAneBridge._ANE_BUCKETS:
        bdir = ane_dir / b
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "model.mil").write_bytes(f"mil-{b}".encode())
        buckets[b] = _dir_digest(bdir)

    (mt_dir / "config.json").write_text("{}", encoding="utf-8")
    (mt_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (mt_dir / "chat_template.jinja").write_text("tmpl", encoding="utf-8")
    (mt_dir / "model.safetensors").write_bytes(b"mt-weights")

    for fname in REQUIRED_SNAPSHOT_FILES:
        (ref_dir / fname).write_bytes(f"ref-{fname}".encode())
    qfile = ref_quant_dir / quant_cache_filename(ref_dir, "q4", "float16")
    qfile.write_bytes(b"q4-fp16-cache")

    def _write_profile(enabled: bool) -> Path:
        p = tmp_path / f"prof_{enabled}.toml"
        ref_block = ""
        if enabled:
            ref_block = f"""
[profiles.m1-pro-nemo-hymt3.refiner]
type = "cohere_2_0_mlx"
enabled = true
model_revision = "{ref_rev}"
quant_mode = "q4"
compute_dtype = "float16"
"""
        p.write_text(
            f"""
schema_version = 1
default_profile_id = "m1-pro-nemo-hymt3"
cache_root = "{cache}"

[server]
port = 18765
allowed_origin = "chrome-extension://{'a' * 32}"

[profiles.m1-pro-nemo-hymt3]
label = "test"
type = "local_pipeline"
enabled = true

[profiles.m1-pro-nemo-hymt3.asr]
type = "speech_cpp_nemo"
model_file = "reazonspeech-nemo-619M-v2-Q8_0.gguf"
threads = 6
decoding = "hybrid"
device = "ane"

[profiles.m1-pro-nemo-hymt3.mt]
type = "hy_mt3_mlx"
model_revision = "{mt_rev}"
{ref_block}""",
            encoding="utf-8",
        )
        return p

    manifest = {
        "run_id": "test-refiner-receipt",
        "bundle": {"native_sha256": _sha256_file(ane_dir / "libnemo_ane.dylib")},
        "roles": {
            "asr_primary": "nemo-baseline",
            "asr_gpu_fallback": "nemo-baseline",
            "mt": "hy-mt3",
            "asr_refiner": "cohere-2.0",
        },
        "models": [
            {
                "key": "nemo-baseline",
                "tokenizer_sha256": _sha256_file(asr_gguf),
                "artifacts": [{"path": asr_gguf.name, "sha256": _sha256_file(asr_gguf)}]
                + [{"path": b, "sha256": d} for b, d in buckets.items()],
            },
            {
                "key": "hy-mt3",
                "repository": "Xylolabs/Hy-MT3-1.8B-MLX-8bit",
                "revision": mt_rev,
                "tokenizer_sha256": _sha256_file(mt_dir / "tokenizer.json"),
                "template_sha256": _sha256_file(mt_dir / "chat_template.jinja"),
                "artifacts": [{"path": "model.safetensors", "sha256": _sha256_file(mt_dir / "model.safetensors")}],
            },
            {
                "key": "cohere-2.0",
                "revision": ref_rev,
                "quant_mode": "q4",
                "compute_dtype": "float16",
                "quant_sha256": _sha256_file(qfile),
                "tokenizer_sha256": _sha256_file(ref_dir / "tokenizer.json"),
                "artifacts": [{"path": fname, "sha256": _sha256_file(ref_dir / fname)} for fname in REQUIRED_SNAPSHOT_FILES],
            },
        ],
    }

    prof_on = _write_profile(True)
    prof_off = _write_profile(False)

    ok = model_receipt(manifest, prof_on, "m1-pro-nemo-hymt3")
    assert ok["status"] == "VERIFIED", ok.get("reason")
    assert ok["refiner_quant_file"].endswith(qfile.name)
    assert ok["refiner_quant_sha256"] == _sha256_file(qfile)

    # Profile off while manifest requires asr_refiner -> BLOCKED
    bad_missing = model_receipt(manifest, prof_off, "m1-pro-nemo-hymt3")
    assert bad_missing["status"] == "BLOCKED"

    # Profile on while manifest omits roles.asr_refiner -> BLOCKED
    manifest_no_ref = json.loads(json.dumps(manifest))
    manifest_no_ref["roles"].pop("asr_refiner")
    bad_extra = model_receipt(manifest_no_ref, prof_on, "m1-pro-nemo-hymt3")
    assert bad_extra["status"] == "BLOCKED"

    # Tampered model.safetensors -> BLOCKED
    orig_weights = (ref_dir / "model.safetensors").read_bytes()
    (ref_dir / "model.safetensors").write_bytes(b"TAMPERED")
    assert model_receipt(manifest, prof_on, "m1-pro-nemo-hymt3")["status"] == "BLOCKED"
    (ref_dir / "model.safetensors").write_bytes(orig_weights)

    # Tampered tokenizer.json -> BLOCKED
    orig_tok = (ref_dir / "tokenizer.json").read_bytes()
    (ref_dir / "tokenizer.json").write_bytes(b"TAMPERED")
    assert model_receipt(manifest, prof_on, "m1-pro-nemo-hymt3")["status"] == "BLOCKED"
    (ref_dir / "tokenizer.json").write_bytes(orig_tok)

    # Tampered pre-quantized cache file -> BLOCKED (manifest pins quant_sha256)
    orig_quant = qfile.read_bytes()
    qfile.write_bytes(b"TAMPERED-QUANT")
    assert model_receipt(manifest, prof_on, "m1-pro-nemo-hymt3")["status"] == "BLOCKED"
    qfile.write_bytes(orig_quant)

    # Pre-quantized cache present on disk while manifest omits quant_sha256 -> BLOCKED
    manifest_no_qsha = json.loads(json.dumps(manifest))
    manifest_no_qsha["models"][2].pop("quant_sha256")
    assert model_receipt(manifest_no_qsha, prof_on, "m1-pro-nemo-hymt3")["status"] == "BLOCKED"

    # Orphan refiner_quant_mode / refiner_compute_dtype without refiner_snapshot -> BLOCKED
    from p0.stage8_eval.asset_receipt import _receipt_files_consistent

    base_off_manifest = json.loads(json.dumps(manifest))
    base_off_manifest["roles"].pop("asr_refiner")
    off_receipt = model_receipt(base_off_manifest, prof_off, "m1-pro-nemo-hymt3")
    assert off_receipt["status"] == "VERIFIED"
    for orphan_field in ("refiner_quant_mode", "refiner_compute_dtype"):
        bad = dict(off_receipt)
        bad[orphan_field] = "q4" if orphan_field == "refiner_quant_mode" else "float16"
        assert _receipt_files_consistent(bad) is False


def test_accept_pcm_preempts_refiner_in_ane_parallel_and_isolates_refiner_errors():
    """Verify accept_pcm() cancels in-flight refiner in ANE parallel mode and uncaught errors don't kill MT."""

    async def _run():
        mt_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-mt")
        asr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-asr")
        vad_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-vad")
        started = threading.Event()
        cancelled = threading.Event()
        trace: list[dict] = []
        ws_sent: list[dict] = []

        class _FakeWs:
            async def send_json(self, payload):
                ws_sent.append(payload)

        conn = Connection(_FakeWs(), None)
        conn.session_id = "sess-c03-err"
        conn.active = True
        conn.accepted = 16000 * 30

        class _FakeTranslator:
            def __init__(self):
                self.last_translate_meta = {}

            def new_session(self):
                return SimpleNamespace(close=lambda: None)

            def translate(self, session, text_ja, **kwargs):
                self.last_translate_meta = {"stop_reason": "eos", "valid": True}
                return "正常译文"

            def commit_pending(self, pending=None):
                return True

            def rollback_pending(self):
                return None

        calls = 0

        class _BoomRefiner:
            def refine(self, samples, *, cancel_event=None, max_new_tokens=256):
                nonlocal calls
                calls += 1
                if calls == 1:
                    started.set()
                    if cancel_event.wait(timeout=3.0):
                        cancelled.set()
                        return RefinerResult("cancelled", "", 0.0, 0.0, 1.0, 0)
                    return RefinerResult("ok", "不应完成", 0.0, 0.0, 1.0, 1)
                raise RuntimeError("boom-metal")

        class _FakeRecognizer:
            ane_active = True
            last_decode_meta = {"asr_backend": "ane"}

            def decode(self, samples, **kwargs):
                return "テスト発話。"

        backend = SimpleNamespace(
            profile=SimpleNamespace(
                asr=SimpleNamespace(
                    max_segment_s=2.8,
                    overlap_ms=450,
                    vad_preroll_ms=200,
                    vad_postroll_ms=100,
                    draft_interval_s=0.0,
                    verify_empty_overlap=False,
                ),
                mt=SimpleNamespace(type="hy_mt3_mlx", pass_speaker=False, glossary={}),
                refiner=SimpleNamespace(min_window_s=4.0, max_window_s=8.0),
            ),
            uses_mlx_asr=False,
            uses_speech_cpp_asr=True,
            uses_ane_asr=True,
            uses_gpu_scheduler=False,
            ane_runtime_active=True,
            _gpu_fallback_lock=threading.Lock(),
            vad_pool=vad_pool,
            asr_pool=asr_pool,
            mt_pool=mt_pool,
            recognizer=_FakeRecognizer(),
            translator=_FakeTranslator(),
            refiner=_BoomRefiner(),
        )

        session = lp.LocalSession(backend, SimpleNamespace(), backend.translator.new_session(), conn.emit, lambda st, **kw: trace.append({"stage": st, **kw}))
        try:
            sr = 16000
            # Prime refiner window #1 via segmenter returning one released chunk on accept_pcm
            chunk = lp._EmittedChunk(0, np.ones(int(4.5 * sr), dtype=np.float32) * 0.05, 0, "vad_natural", None, int(4.5 * sr))
            session.segmenter.push = lambda frame: [chunk]
            session.segmenter.peek_prospective_valley_cut = lambda n: None
            session.segmenter.snapshot_draft = lambda: None
            session.segmenter.max_segment_samples = 0

            await session.accept_pcm(b"\x00" * 2048)
            assert await asyncio.to_thread(started.wait, 3.0)

            # Second real accept_pcm() release must cancel in-flight refiner immediately BEFORE asr_pool runs
            chunk2 = lp._EmittedChunk(int(4.5 * sr), np.ones(int(4.5 * sr), dtype=np.float32) * 0.05, 0, "vad_natural", None, int(9.0 * sr))
            session.segmenter.push = lambda frame: [chunk2]
            await session.accept_pcm(b"\x00" * 2048)
            assert await asyncio.to_thread(cancelled.wait, 3.0)

            # Finish: refiner #2 raises RuntimeError("boom-metal") -> isolated as refiner_end(status="error")
            session.segmenter.push = lambda frame: []
            session._asr_input_done = True
            session._ane_asr_ready.set()
            await asyncio.wait_for(asyncio.gather(session._cpp_asr_task, session.mt_task), timeout=5.0)
        finally:
            await session.aclose()
            mt_pool.shutdown()
            asr_pool.shutdown()
            vad_pool.shutdown()

        assert not conn.failure.done(), conn.failure.result()
        err_ends = [r for r in trace if r["stage"] == "refiner_end" and r["status"] == "error"]
        assert len(err_ends) == 1
        assert "boom-metal" in err_ends[0]["error"]
        finals = [m for m in ws_sent if m["type"] == "caption"]
        assert [m["seq"] for m in finals] == [1, 2]

    asyncio.run(_run())
