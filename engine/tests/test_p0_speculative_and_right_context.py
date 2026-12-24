"""P0 tests: speculative valley pre-ASR, right-context verification, and cross-boundary dup guard."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
from pathlib import Path
import socket
from threading import Event, Lock, Thread
import time
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from subtitle_service import app, local_pipeline as lp
from subtitle_service.config import load_settings, load_token
from subtitle_service.right_context import (
    FRAME_SAMPLES,
    MAX_RIGHT_SAMPLES,
    choose_right,
    strip_cross_boundary_dup_char,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "protocol/v1.schema.json").read_text(encoding="utf-8"))
FIXTURE = json.loads((ROOT / "protocol/v1.fixture.json").read_text(encoding="utf-8"))
ORIGIN = "chrome-extension://" + "a" * 32
TOKEN = "fixture-token"


def _make_config(tmp_path: Path):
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
type = "hy_mt2_mlx"
model_revision = "{"1" * 40}"
''',
        encoding="utf-8",
    )
    return load_settings(toml)


def _run_ws_exchange(
    config,
    backend,
    frames: list[bytes],
    *,
    cancel_mid: bool = False,
    before_frame=None,
):
    async def run(port: int):
        uri = f"ws://127.0.0.1:{port}/v1/captions"
        async with asyncio.timeout(5), connect(uri, origin=ORIGIN, proxy=None) as ws:
            await ws.send(json.dumps(FIXTURE["start"]))
            ready = json.loads(await ws.recv())
            assert ready["type"] == "ready", ready
            for idx, frame in enumerate(frames):
                if before_frame is not None:
                    before_frame(idx)
                await ws.send(frame)
                await asyncio.sleep(0.02)
                if cancel_mid and idx == 0:
                    await ws.send(json.dumps({"type": "cancel"}))
                    break
            else:
                await ws.send(json.dumps(FIXTURE["finish"]))
            messages = []
            while True:
                msg = json.loads(await ws.recv())
                jsonschema.validate(msg, SCHEMA)
                messages.append(msg)
                if msg["type"] == "finished":
                    with pytest.raises(ConnectionClosed) as exc:
                        await ws.recv()
                    assert exc.value.rcvd.code == 1000
                    return ready["session_id"], messages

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
            return asyncio.run(run(config.server.port))
        finally:
            server.should_exit = True
            thread.join(4)
            assert not thread.is_alive()


class _AlwaysSpeechVad:
    def __init__(self, *, pause_at_sample: int | None = None):
        self._total = 0
        self._pause_at = pause_at_sample
        self._q = []
        self._speaking = True

    def accept_waveform(self, arr):
        prev = self._total
        self._total += len(arr)
        if self._pause_at is not None and prev < self._pause_at <= self._total:
            self._speaking = False
            self._q.append(
                SimpleNamespace(start=0, samples=np.zeros(self._pause_at, dtype=np.float32))
            )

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
        if self._total > 0 and self._pause_at is None:
            self._q.append(
                SimpleNamespace(start=0, samples=np.zeros(self._total, dtype=np.float32))
            )


def test_peek_prospective_valley_cut_readonly_exact_match_and_termination_misses():
    # 1. Exact match on forced cut with zero mutation of segmenter state
    vad = _AlwaysSpeechVad()
    seg = lp._SmartSegmenter(vad, max_segment_s=2.8, overlap_ms=450)
    rng = np.random.default_rng(7)
    pcm = (rng.normal(0.0, 0.2, size=16000 * 6) * 32767).astype("<i2")
    packet = 1024
    matched = 0
    for pos in range(0, len(pcm), packet):
        frame = pcm[pos : pos + packet].tobytes()
        guess = seg.peek_prospective_valley_cut(packet)
        state_before = (
            seg.total_samples,
            seg._buf_origin,
            seg._speech_origin,
            seg._burst_cut_sample,
            seg._last_emitted_end,
            seg._last_draft_end,
        )
        guess_again = seg.peek_prospective_valley_cut(packet)
        state_after = (
            seg.total_samples,
            seg._buf_origin,
            seg._speech_origin,
            seg._burst_cut_sample,
            seg._last_emitted_end,
            seg._last_draft_end,
        )
        assert state_before == state_after
        if guess is not None:
            assert guess_again is not None
            assert guess.start_sample == guess_again.start_sample
            assert guess.dedup_before_sample == guess_again.dedup_before_sample
            assert np.array_equal(guess.samples, guess_again.samples)
        released = seg.push(frame)
        if guess is not None:
            assert len(released) == 1
            actual = released[0]
            assert actual.cut_reason == "energy_valley"
            assert actual.start_sample == guess.start_sample
            assert actual.dedup_before_sample == guess.dedup_before_sample
            assert np.array_equal(actual.samples, guess.samples)
            matched += 1
    assert matched >= 2

    # 2. Counterexample A: stream EOF flush arrives instead of next PCM packet
    seg_eof = lp._SmartSegmenter(_AlwaysSpeechVad(), max_segment_s=2.8, overlap_ms=450)
    count_to_one_short = (int(round(2.8 * 16000)) - 1) // packet * packet
    for pos in range(0, count_to_one_short, packet):
        assert seg_eof.push(pcm[pos : pos + packet].tobytes()) == []
    guess_eof = seg_eof.peek_prospective_valley_cut(packet)
    assert guess_eof is not None
    flushed = seg_eof.push(None)
    assert flushed and flushed[0].cut_reason == "vad_natural"

    # 3. Counterexample B: VAD natural pause ends utterance on the next frame
    pause_sample = count_to_one_short + 512
    seg_nat = lp._SmartSegmenter(
        _AlwaysSpeechVad(pause_at_sample=pause_sample), max_segment_s=2.8, overlap_ms=450
    )
    for pos in range(0, count_to_one_short, packet):
        assert seg_nat.push(pcm[pos : pos + packet].tobytes()) == []
    guess_nat = seg_nat.peek_prospective_valley_cut(packet)
    assert guess_nat is not None
    natural = seg_nat.push(pcm[count_to_one_short : count_to_one_short + packet].tobytes())
    assert natural and natural[0].cut_reason == "vad_natural"

    # 4. Large lookahead whose energy-valley window reaches unseen samples returns None cleanly
    seg_big = lp._SmartSegmenter(_AlwaysSpeechVad(), max_segment_s=2.8, overlap_ms=450)
    short_len = (int(round(2.8 * 16000)) - 2000) // packet * packet
    for pos in range(0, short_len, packet):
        assert seg_big.push(pcm[pos : pos + packet].tobytes()) == []
    assert seg_big.peek_prospective_valley_cut(next_frame_samples=3200) is None


def test_right_context_policy_and_cross_boundary_dup_guard():
    # 1. Accept 冷凍庫 -> 劣等感 (interior substitution with >= 2-frame clearance)
    boundary = 10_261_504
    end = 10_309_728
    base_toks = ((10, 10_270_000), (20, 10_280_000), (30, 10_290_000), (40, 10_300_000))
    right_toks = ((10, 10_270_000), (20, 10_280_000), (31, 10_290_000), (41, 10_308_064))
    assert choose_right("このままだと冷凍庫", "このままだと劣等感", base_toks, right_toks, boundary, end) is True

    # 2. Reject opening うん行くよ私運 (divergence within 2 frames of cut)
    op_start, op_end = 384_768, 428_768
    op_base = ((1, 390_000), (2, 427_400))
    op_right = ((1, 390_000), (3, 427_500), (4, 429_200))
    assert choose_right("うん行くよ私も", "うん行くよ私運", op_base, op_right, op_start, op_end) is False

    # 3. Exact 2-frame boundary clearance threshold
    assert choose_right(
        "ab", "ac",
        ((1, 0), (2, 1000)),
        ((1, 0), (3, 1000)),
        0, 1000 + 2 * FRAME_SAMPLES,
    ) is True
    assert choose_right(
        "ab", "ac",
        ((1, 0), (2, 1000)),
        ((1, 0), (3, 1001)),
        0, 1000 + 2 * FRAME_SAMPLES,
    ) is False

    # 4. Reject collapse to empty and pure prefix extension/deletion
    assert choose_right("あいう", "", base_toks, right_toks, boundary, end) is False
    assert choose_right("あいう", "あいうえ", base_toks, ((10, 10_270_000), (20, 10_280_000)), boundary, end) is False
    assert choose_right("あいうえ", "あいう", base_toks, ((10, 10_270_000), (20, 10_280_000)), boundary, end) is False

    # 5. Strip duplicated 感 at cut anchor (within ±80ms of prev anchor or cut)
    assert strip_cross_boundary_dup_char(
        "感で押しつぶされそうだから",
        dup_char="感",
        first_token_sample=10_309_000,
        boundary_sample=10_309_728,
        prev_token_sample=10_308_064,
    ) == ("で押しつぶされそうだから", True)
    assert strip_cross_boundary_dup_char(
        "感で押しつぶされそうだから",
        dup_char="感",
        first_token_sample=10_308_064,
        boundary_sample=10_309_728,
        prev_token_sample=10_308_064,
    ) == ("で押しつぶされそうだから", True)

    # 6. Preserve 772ms double-ん counterexample (prev=1642432, boundary=1649504, next=1654784)
    assert strip_cross_boundary_dup_char(
        "んなとこにデモンボックスなんてあったっけ?",
        dup_char="ん",
        first_token_sample=1_654_784,
        boundary_sample=1_649_504,
        prev_token_sample=1_642_432,
    ) == ("んなとこにデモンボックスなんてあったっけ?", False)

    # 7. Preserve untimed token (first_token_sample=0) and non-matching char
    assert strip_cross_boundary_dup_char(
        "感で押しつぶされそうだから",
        dup_char="感",
        first_token_sample=0,
        boundary_sample=10_309_728,
        prev_token_sample=10_308_064,
    ) == ("感で押しつぶされそうだから", False)
    assert strip_cross_boundary_dup_char(
        "で押しつぶされそうだから",
        dup_char="感",
        first_token_sample=10_309_728,
        boundary_sample=10_309_728,
        prev_token_sample=10_308_064,
    ) == ("で押しつぶされそうだから", False)


def test_decode_owned_speech_right_context_fallbacks():
    cut, end = 16000, 22400
    right = np.ones(FRAME_SAMPLES * 2, dtype=np.float32)

    for case in ("exception", "non_ane", "cancelled"):
        cancelled = Event()
        calls = []

        class FakeRec:
            ane_active = True
            _ane = SimpleNamespace(last_timed_tokens=())
            last_decode_meta = {}

            def _get_speech_gate(self):
                return SimpleNamespace(has_speech=lambda _a: True)

            def decode(self, audio, **kwargs):
                calls.append(len(audio))
                if len(calls) == 1:
                    self.last_decode_meta = {"backend": "ane", "last_token_end_sample": 20000}
                    self._ane.last_timed_tokens = ((1, 17000), (2, 18000))
                    return "このままだと冷凍庫"
                if case == "exception":
                    self.last_decode_meta = {"backend": "speech_cpp_gpu", "last_token_end_sample": 0}
                    self._ane.last_timed_tokens = ()
                    raise RuntimeError("boom")
                if case == "non_ane":
                    self.last_decode_meta = {"backend": "speech_cpp_gpu", "last_token_end_sample": 20000}
                    self._ane.last_timed_tokens = ((1, 17000), (3, 18000))
                    return "このままだと劣等感"
                cancelled.set()
                self.last_decode_meta = {"backend": "ane", "last_token_end_sample": 20000}
                return "このままだと劣等感"

        rec = FakeRec()
        fake_sess = SimpleNamespace(
            backend=SimpleNamespace(recognizer=rec),
            cancelled=cancelled,
            _asr_trace_fields=lambda: {"asr_backend": rec.last_decode_meta.get("backend")},
        )
        item = lp._PendingAudio(
            1, 15000, end, np.zeros(end - 15000, dtype=np.float32),
            True, cut, "", 0, "energy_valley", True, right, end + len(right),
        )
        text, info = lp.LocalSession._decode_owned_speech(fake_sess, item, None)
        assert len(calls) == 2
        if case == "cancelled":
            assert text == ""
            assert info["status"] == "cancelled"
        else:
            assert text == "このままだと冷凍庫"
            assert info["right_selected"] is False
            assert rec.last_decode_meta["backend"] == "ane"
            assert rec._ane.last_timed_tokens == ((1, 17000), (2, 18000))
            if case == "exception":
                assert info["right_error"] == "RuntimeError"


@pytest.mark.parametrize("case", ["hit_ready", "hit_inflight", "miss_natural", "miss_eof", "cancel"])
def test_speculative_pre_asr_lifecycle_websocket(tmp_path, case):
    config = _make_config(tmp_path)
    spec_started = Event()
    spec_done = Event()
    release_spec = Event()
    spec_cancelled = Event()
    calls = []
    traces = []
    observed_inflight = []

    frame0 = np.full(1024, 1000, dtype="<i2").tobytes()
    frame1 = np.full(1024, 1000, dtype="<i2").tobytes()
    spec_pcm = np.full(1024 if case == "miss_eof" else 2048, 1000, dtype="<i2").astype(np.float32) / 32768.0
    spec_chunk = lp._EmittedChunk(0, spec_pcm, 0, "energy_valley")

    class Recognizer:
        last_decode_meta = {}

        def decode(self, pcm, *, cancel_event=None, start_sample=0, dedup_before_sample=0, **kwargs):
            calls.append((start_sample, start_sample + len(pcm), dedup_before_sample))
            if case in ("hit_inflight", "cancel") and len(calls) == 1:
                spec_started.set()
                deadline = time.monotonic() + 2.0
                while not release_spec.is_set() and time.monotonic() < deadline:
                    if cancel_event is not None and cancel_event.is_set():
                        spec_cancelled.set()
                        return ""
                    time.sleep(0.005)
            self.last_decode_meta = {
                "backend": "ane",
                "first_token_sample": 200,
                "last_token_end_sample": 1800,
            }
            if len(calls) == 1:
                spec_done.set()
            return "こんにちは。"

    class Translator:
        last_translate_meta = {"stop_reason": "eos", "valid": True}

        def translate_draft(self, session, text, **kwargs):
            return ""

        def translate(self, session, text, *, on_delta, **kwargs):
            on_delta("你好")
            return "你好。"

    class Backend:
        uses_ane_asr = ane_runtime_active = uses_speech_cpp_asr = True
        uses_mlx_asr = uses_gpu_scheduler = False
        _gpu_fallback_lock = Lock()
        profile = SimpleNamespace(
            asr=SimpleNamespace(max_segment_s=2.8, overlap_ms=450, draft_interval_s=0.0, verify_empty_overlap=False)
        )
        recognizer = Recognizer()
        translator = Translator()

        async def warmup(self):
            pass

        async def available(self):
            return True

        async def aclose(self):
            pass

        async def open(self, emit, *, record=None):
            session_ref = []

            def rec_cb(stage, **kw):
                traces.append((stage, kw))
                if case == "hit_inflight" and stage == "vad_released" and session_ref:
                    observed_inflight.append(session_ref[0]._inflight_spec is not None)
                    release_spec.set()
                if record is not None:
                    record(stage, **kw)

            session = lp.LocalSession(self, object(), lp._NoopSession(), emit, rec_cb)
            session_ref.append(session)
            step = 0

            def push(frame):
                nonlocal step
                step += 1
                if frame is None:
                    if case == "miss_eof":
                        return [lp._EmittedChunk(0, spec_pcm, 0, "vad_natural")]
                    return []
                if step == 1:
                    return []
                if case == "hit_ready" and step == 2:
                    return [lp._EmittedChunk(0, spec_pcm, 0, "energy_valley")]
                if case == "hit_inflight" and step == 2:
                    assert spec_started.is_set()
                    return [lp._EmittedChunk(0, spec_pcm, 0, "energy_valley")]
                if case == "miss_natural" and step == 2:
                    return [lp._EmittedChunk(0, spec_pcm, 0, "vad_natural")]
                return []

            def peek(n):
                if step == 1:
                    return spec_chunk
                return None

            session.segmenter.push = push
            session.segmenter.peek_prospective_valley_cut = peek
            return session

    def _sync_before_frame(idx: int) -> None:
        if idx == 1:
            if case == "hit_ready":
                assert spec_done.wait(1.0)
            elif case == "hit_inflight":
                assert spec_started.wait(1.0)

    backend = Backend()
    frames = [frame0, frame1] if case != "miss_eof" else [frame0]
    sid, messages = _run_ws_exchange(
        config,
        backend,
        frames,
        cancel_mid=(case == "cancel"),
        before_frame=_sync_before_frame,
    )
    cues = [m for m in messages if m["type"] in ("caption_delta", "caption", "caption_discard")]
    assert all(m["session_id"] == sid for m in cues)

    if case == "cancel":
        assert spec_cancelled.wait(1.0)
        assert not any(m["type"] == "caption" for m in cues)
        return

    assert [(m["type"], m["text_zh"]) for m in cues] == [
        ("caption_delta", "你好"),
        ("caption", "你好。"),
    ]
    asr_ends = [kw for st, kw in traces if st == "asr_end"]
    assert len(asr_ends) == 1
    if case == "hit_inflight":
        assert observed_inflight == [True]
    if case in ("hit_ready", "hit_inflight"):
        assert len(calls) == 1
        assert asr_ends[0].get("speculative_hit") is True
    else:
        assert len(calls) == 2
        assert asr_ends[0].get("speculative_hit") is None


def test_right_context_replaces_noun_and_strips_adjacent_dup_websocket(tmp_path):
    config = _make_config(tmp_path)
    traces = []
    boundary = 1600
    seg1_end = 6400
    seg2_start = 4800
    seg2_end = 9600
    right = np.full(FRAME_SAMPLES * 2, 0.25, dtype=np.float32)

    class Recognizer:
        ane_active = True
        _ane = SimpleNamespace(last_timed_tokens=())
        last_decode_meta = {}

        def _get_speech_gate(self):
            return SimpleNamespace(has_speech=lambda _a: True)

        def decode(self, pcm, *, start_sample=0, dedup_before_sample=0, end_before_sample=None, **kwargs):
            if start_sample == 0 and end_before_sample is None:
                self.last_decode_meta = {"backend": "ane", "first_token_sample": 0, "last_token_end_sample": 0}
                self._ane.last_timed_tokens = ()
                return ""
            if start_sample == boundary and end_before_sample == seg1_end:
                if len(pcm) == seg1_end - boundary:
                    self._ane.last_timed_tokens = ((1, 2000), (2, 3000))
                    self.last_decode_meta = {
                        "backend": "ane",
                        "first_token_sample": 2000,
                        "last_token_end_sample": 3000,
                    }
                    return "このままだと冷凍庫"
                assert len(pcm) == (seg1_end - boundary) + len(right)
                self._ane.last_timed_tokens = ((1, 2000), (3, 3000), (9, 6800))
                self.last_decode_meta = {
                    "backend": "ane",
                    "first_token_sample": 2000,
                    "last_token_end_sample": 5800,
                }
                return "このままだと劣等感"
            assert start_sample == seg2_start and dedup_before_sample == seg1_end
            assert kwargs["prev_last_tok_sample"] == 0
            assert kwargs["prev_ja"] == "このままだと劣等感"
            self.last_decode_meta = {
                "backend": "ane",
                "first_token_sample": 6200,
                "last_token_end_sample": 8800,
            }
            return "感で押しつぶされそうだから"

    class Translator:
        last_translate_meta = {"stop_reason": "eos", "valid": True}

        def translate_draft(self, session, text, **kwargs):
            return ""

        def translate(self, session, text, *, on_delta, **kwargs):
            if text == "このままだと劣等感":
                on_delta("照这样下去")
                return "照这样下去，劣等感"
            assert text == "で押しつぶされそうだから"
            on_delta("感觉")
            return "快要被压垮了"

    class Backend:
        uses_ane_asr = ane_runtime_active = uses_speech_cpp_asr = True
        uses_mlx_asr = uses_gpu_scheduler = False
        _gpu_fallback_lock = Lock()
        profile = SimpleNamespace(
            asr=SimpleNamespace(max_segment_s=2.8, overlap_ms=450, draft_interval_s=0.0, verify_empty_overlap=True)
        )
        recognizer = Recognizer()
        translator = Translator()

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
                if step == 2:
                    pcm1 = np.full(seg1_end, 0.1, dtype=np.float32)
                    return [lp._EmittedChunk(0, pcm1, boundary, "energy_valley", right, seg1_end + len(right))]
                if step == 3:
                    pcm2 = np.full(seg2_end - seg2_start, 0.1, dtype=np.float32)
                    return [lp._EmittedChunk(seg2_start, pcm2, seg1_end, "vad_tail")]
                return []

            session.segmenter.push = push
            return session

    backend = Backend()
    # Gateway accepts <= 3200 samples per binary frame (max 200ms at 16kHz).
    frames = [
        np.full(3200, 500, dtype="<i2").tobytes(),
        np.full(3200, 500, dtype="<i2").tobytes(),
        np.full(3200, 500, dtype="<i2").tobytes(),
    ]
    sid, messages = _run_ws_exchange(config, backend, frames)
    cues = [m for m in messages if m["type"] in ("caption_delta", "caption", "caption_discard")]
    assert all(m["session_id"] == sid for m in cues)
    assert [(m["type"], m["text_zh"], m["seq"]) for m in cues] == [
        ("caption_delta", "照这样下去", 1),
        ("caption", "照这样下去，劣等感", 1),
        ("caption_delta", "感觉", 2),
        ("caption", "快要被压垮了", 2),
    ]
    asr_ends = [kw for st, kw in traces if st == "asr_end"]
    assert asr_ends[0]["owned_audio_verification"]["right_selected"] is True
    assert asr_ends[0]["text_ja"] == "このままだと劣等感"
    assert asr_ends[1]["right_boundary_dup_stripped"] == "感"
    assert asr_ends[1]["text_ja"] == "で押しつぶされそうだから"


def test_dedup_boundary_trim_clears_first_token_sample_and_clips_owned_audio():
    # 1. NeMoAneBridge.transcribe clears last_first_token_sample when _dedup_boundary_ja trims prefix
    bridge = lp.NeMoAneBridge.__new__(lp.NeMoAneBridge)
    bridge._handle = object()
    bridge._has_timings = False
    bridge._retired_logged = False
    bridge._CANCEL_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
    bridge.last_timings = None
    bridge.last_token_end_sample = 0
    bridge.last_first_token_sample = 0
    bridge.last_timed_tokens = ()

    class FakeAneLib:
        def nemo_ane_retired(self, _h):
            return 0

        def nemo_ane_transcribe(self, _h, _ptr, _n, _pad, _beam, _cb, _ud, out_buf, cap, toks, _max_t, n_toks, *_rest):
            ctypes.memset(out_buf, 0, cap)
            raw = "劣等感で押しつぶされそう".encode("utf-8")
            ctypes.memmove(out_buf, raw, len(raw))
            for i, (tid, fr) in enumerate(((1, 10), (2, 11), (3, 12))):
                toks[i].token_id = tid
                toks[i].frame = fr
            n_toks._obj.value = 3
            return 0

        def nemo_ane_detokenize(self, _h, ids_ptr, n_ids, detok_buf, cap):
            ctypes.memset(detok_buf, 0, cap)
            raw = "劣等感で押しつぶされそう".encode("utf-8")
            ctypes.memmove(detok_buf, raw, len(raw))
            return 0

    bridge._lib = FakeAneLib()
    pcm = np.arange(lp.RATE, dtype=np.float32)
    out = bridge.transcribe(
        pcm,
        pad_samples=8000,
        use_beam=2,
        start_sample=32800,
        dedup_before_sample=40000,
        prev_last_tok_sample=0,
        prev_ja="このままだと劣等",
    )
    assert out == "感で押しつぶされそう"
    # Fail closed: stale timestamp of removed prefix "劣等" must NOT survive.
    assert bridge.last_first_token_sample == 0
    assert strip_cross_boundary_dup_char(
        out,
        dup_char="感",
        first_token_sample=bridge.last_first_token_sample,
        boundary_sample=40000,
        prev_token_sample=39000,
    ) == (out, False)

    # 2. SpeechCppNeMoRecognizer.decode clips owned_audio to end_before_sample and resets meta on cancel
    gate_lengths = []
    rec = lp.SpeechCppNeMoRecognizer.__new__(lp.SpeechCppNeMoRecognizer)
    rec._model = object()
    rec._device = "cpu"
    rec._fallback_device = "cpu"
    rec._ane = None
    rec._pad_samples = 6400
    rec._pad_s = 0.4
    rec._decoding = b"hybrid"
    rec._speech_gate = SimpleNamespace(has_speech=lambda arr, **_kw: gate_lengths.append(len(arr)) or True)
    rec._speech_gate_failed = False
    rec.last_decode_meta = {}

    class FakeCppLib:
        def speech_request_new(self, *_a): return 0
        def speech_request_free(self, *_a): pass
        def speech_request_set_audio(self, *_a): return 0
        def speech_request_set_string(self, *_a): return 0
        def speech_request_set_bool(self, *_a): return 0
        def speech_request_set_progress(self, *_a): return 0
        def speech_transcribe(self, *_a): return 0
        def speech_request_result(self, *_a): return 1
        def speech_result_untimed(self, *_a): return 0
        def speech_result_token_count(self, *_a): return 2

        def speech_result_token(self, _r, idx, st_p, en_p, tp_p):
            st, en, txt = ((0.40, 0.40, "新"), (0.48, 0.48, "文"))[idx]
            st_p._obj.value = st
            en_p._obj.value = en
            tp_p._obj.value = txt.encode("utf-8")
            return 0

        def speech_result_text(self, *_a):
            return "新文".encode("utf-8")

    rec._lib = FakeCppLib()
    owned_len = int(1.6 * lp.RATE)  # >= BGM_GATE_MIN_AUDIO_S so speech_gate is invoked
    right_len = 2560
    joined = np.ones(owned_len + right_len, dtype=np.float32)
    text = rec.decode(
        joined,
        start_sample=16000,
        dedup_before_sample=16000,
        end_before_sample=16000 + owned_len,
    )
    assert text == "新文"
    assert gate_lengths == [owned_len]
    assert rec.last_decode_meta["first_token_sample"] == 16000

    # Cancel early-exit clears first_token_sample and last_token_end_sample (no stale metadata leak)
    ev = Event()
    ev.set()
    assert rec.decode(joined, cancel_event=ev) == ""
    assert rec.last_decode_meta["backend"] == "cancelled"
    assert rec.last_decode_meta["first_token_sample"] == 0
    assert rec.last_decode_meta["last_token_end_sample"] == 0

