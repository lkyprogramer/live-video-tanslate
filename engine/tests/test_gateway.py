import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import time
import socket
from threading import Thread

import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from fastapi.testclient import TestClient
import jsonschema
import pytest
from starlette.websockets import WebSocketDisconnect

from subtitle_service import app
from subtitle_service.backend import Caption, CaptionDelta
from subtitle_service.config import load_settings, load_token

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = "chrome-extension://" + "a" * 32
HEADERS = {"origin": ORIGIN, "host": "127.0.0.1:18765"}
TOKEN = "fixture-token"
FIXTURE = json.loads((ROOT / "protocol/v1.fixture.json").read_text())
SCHEMA = json.loads((ROOT / "protocol/v1.schema.json").read_text())


class Fake:
    def __init__(self, *, warmup=0, block=0, tail="我这边有照片。"):
        self.warmup_delay = warmup
        self.block = block
        self.tail = tail
        self.closed = 0
        self.opened = 0

    async def warmup(self):
        await asyncio.sleep(self.warmup_delay)

    async def available(self):
        return True

    async def open(self, emit, *, record=None):
        self.opened += 1
        return FakeSession(self, emit)

    async def aclose(self):
        pass


class FakeSession:
    def __init__(self, engine, emit):
        self.engine = engine
        self.emit = emit
        self.samples = 0

    async def accept_pcm(self, frame):
        if self.engine.block:
            await asyncio.sleep(self.engine.block)
        self.samples += len(frame) // 2
        await self.emit(Caption(0, self.samples, "ショー将解释越位规则。"))

    async def finish(self):
        if self.samples:
            await self.emit(Caption(0, self.samples, self.engine.tail))

    async def aclose(self):
        self.engine.closed += 1


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "profiles.toml"
    path.write_text((ROOT / "engine/config/profiles.example.toml").read_text().replace(
        "chrome-extension://<extension-id>", ORIGIN,
    ))
    return load_settings(path)


@contextmanager
def client(config, backend=None, *, ready=True):
    engine = backend or Fake()
    with TestClient(app.create_app(config, TOKEN, {"reazon-hy": engine}),
                    base_url="http://127.0.0.1:18765") as c:
        if ready:
            deadline = time.monotonic() + 2
            while c.get("/v1/health").status_code != 200:
                assert time.monotonic() < deadline
                time.sleep(.005)
        yield c, engine


def websocket(c, headers=HEADERS):
    return c.websocket_connect("/v1/captions", headers=headers)


def start(ws, **updates):
    ws.send_json(FIXTURE["start"] | updates)
    response = ws.receive_json()
    jsonschema.validate(response, SCHEMA)
    return response


def assert_error(ws, kind, close_code):
    response = ws.receive_json()
    assert response["type"] == "error" and response["code"] == kind
    with pytest.raises(WebSocketDisconnect) as caught:
        ws.receive_json()
    assert caught.value.code == close_code


def test_contract_and_drain(config):
    for event in FIXTURE.values():
        jsonschema.validate(event, SCHEMA)
    with client(config) as (c, backend):
        assert c.get("/v1/profiles").status_code == 401
        headers = HEADERS | {"authorization": f"Bearer {TOKEN}"}
        assert c.get("/v1/profiles", headers=headers).json() == {
            "default_profile_id": "reazon-hy",
            "profiles": [{"id": "reazon-hy", "label": "ReazonSpeech · 本地简中", "available": True}],
        }
        assert c.options("/v1/profiles", headers=HEADERS | {
            "access-control-request-method": "GET", "access-control-request-headers": "authorization",
        }).headers["access-control-allow-origin"] == ORIGIN
        with websocket(c) as ws:
            ready = start(ws)
            sid = ready["session_id"]
            ws.send_bytes(bytes(6400))
            ws.send_bytes(bytes(6))
            ws.send_json(FIXTURE["finish"])
            for _ in range(2):
                assert ws.receive_json() == FIXTURE["warning"] | {"session_id": sid}
            assert ws.receive_json() == FIXTURE["caption"] | {"session_id": sid, "end_sample": 3203}
            assert ws.receive_json() == FIXTURE["finished"] | {"session_id": sid, "accepted_samples": 3203}
            with pytest.raises(WebSocketDisconnect) as caught:
                ws.receive_json()
            assert caught.value.code == 1000
        assert backend.closed == 1


@pytest.mark.parametrize("override,code,close", [
    ({"token": "wrong"}, "unauthorized", 4401),
    ({"profile_id": "absent"}, "unknown_profile", 4400),
    ({"profile_id": "whisper-small"}, "profile_unavailable", 1011),
    ({"version": True}, "unsupported_version", 4400),
    ({"audio": {"format": "s16le", "sample_rate": 16000.0, "channels": 1}}, "invalid_audio", 4400),
])
def test_start_rejected(config, override, code, close):
    with client(config) as (c, backend), websocket(c) as ws:
        ws.send_json(FIXTURE["start"] | override)
        assert_error(ws, code, close)
        assert backend.opened == 0


def test_origin_and_host(config):
    with client(config) as (c, backend):
        for name, value in (("origin", "https://example.org"), ("host", "example.org")):
            with pytest.raises(WebSocketDisconnect):
                with websocket(c, HEADERS | {name: value}):
                    pass
            assert c.get("/v1/health", headers=HEADERS | {name: value}).status_code == 403
        assert backend.opened == 0


def test_not_ready(config):
    with client(config, Fake(warmup=.2), ready=False) as (c, _):
        assert c.get("/v1/health").status_code == 503
        with websocket(c) as ws:
            ws.send_json(FIXTURE["start"])
            assert_error(ws, "profile_unavailable", 1011)


@pytest.mark.parametrize("frames", [(b"",), (b"x",), (b"x"*6402,), (b"xx", b"xx")])
def test_bad_audio(config, frames):
    with client(config) as (c, _), websocket(c) as ws:
        start(ws)
        for frame in frames:
            ws.send_bytes(frame)
        response = ws.receive_json()
        if response["type"] == "warning":
            response = ws.receive_json()
        assert response["type"] == "error" and response["code"] == "invalid_audio"


def test_overload_and_drain_timeout(config, monkeypatch):
    monkeypatch.setattr(app, "QUEUE_TIMEOUT", .03)
    monkeypatch.setattr(app, "DRAIN_TIMEOUT", .03)
    with client(config, Fake(block=5)) as (c, backend):
        with websocket(c) as ws:
            start(ws)
            for _ in range(23):
                ws.send_bytes(bytes(6400))
            assert_error(ws, "overloaded", 1013)
        with websocket(c) as ws:
            start(ws)
            ws.send_bytes(bytes(6400))
            ws.send_json(FIXTURE["finish"])
            assert_error(ws, "drain_timeout", 1011)
        assert backend.closed == 2


def test_cancel_releases_and_isolates_sessions(config):
    backend = Fake(block=5)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        config.server.port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app.create_app(config, TOKEN, {"reazon-hy": backend}),
                                              log_level="error", ws="websockets-sansio"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        deadline = time.monotonic() + 3
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(.01)

        async def exercise():
            uri = f"ws://127.0.0.1:{config.server.port}/v1/captions"
            async with asyncio.timeout(4):
                async with connect(uri, origin=ORIGIN, proxy=None) as old:
                    await old.send(json.dumps(FIXTURE["start"]))
                    previous = json.loads(await old.recv())["session_id"]
                    await old.send(bytes(6400))
                    async with connect(uri, origin=ORIGIN, proxy=None) as second:
                        await second.send(json.dumps(FIXTURE["start"]))
                        assert json.loads(await second.recv())["code"] == "busy"
                        with pytest.raises(ConnectionClosed):
                            await second.recv()
                while backend.closed != 1:
                    await asyncio.sleep(.01)
                backend.block = 0
                async with connect(uri, origin=ORIGIN, proxy=None) as ws:
                    await ws.send(json.dumps(FIXTURE["start"]))
                    sid = json.loads(await ws.recv())["session_id"]
                    assert sid != previous
                    await ws.send(bytes(6400))
                    await ws.send(json.dumps(FIXTURE["finish"]))
                    assert json.loads(await ws.recv())["type"] == "warning"
                    assert json.loads(await ws.recv()) == FIXTURE["caption"] | {"session_id": sid}
                    assert json.loads(await ws.recv())["accepted_samples"] == 3200
        try:
            asyncio.run(exercise())
        finally:
            server.should_exit = True
            thread.join(4)
            assert not thread.is_alive()


def test_private_token(tmp_path):
    path = tmp_path / "token"
    value = load_token(path, create=True)
    assert load_token(path, create=True) == value
    path.chmod(0o644)
    with pytest.raises(ValueError, match="private"):
        load_token(path, create=False)


def test_64ms_frames_and_caption_delta_contract(config):
    class DeltaSession:
        def __init__(self, emit):
            self.emit = emit
            self.samples = 0

        async def accept_pcm(self, frame):
            self.samples += len(frame) // 2

        async def finish(self):
            await self.emit(CaptionDelta(0, self.samples, "これは仮名"))  # skipped silently
            await self.emit(CaptionDelta(0, self.samples, "先看"))
            await self.emit(Caption(0, self.samples, "先看这个。"))

        async def aclose(self):
            pass

    class DeltaBackend(Fake):
        async def open(self, emit, *, record=None):
            return DeltaSession(emit)

    with client(config, DeltaBackend()) as (c, _), websocket(c) as ws:
        sid = start(ws)["session_id"]
        ws.send_bytes(bytes(2048))
        ws.send_bytes(bytes(2048))
        ws.send_json(FIXTURE["finish"])
        d1 = ws.receive_json()
        jsonschema.validate(d1, SCHEMA)
        assert d1 == {
            "type": "caption_delta",
            "session_id": sid,
            "seq": 1,
            "start_sample": 0,
            "end_sample": 2048,
            "text_zh": "先看",
        }
        c1 = ws.receive_json()
        jsonschema.validate(c1, SCHEMA)
        assert c1["type"] == "caption" and c1["seq"] == 1 and c1["text_zh"] == "先看这个。"
        fin = ws.receive_json()
        assert fin["type"] == "finished" and fin["accepted_samples"] == 2048


def test_caption_delta_kind_provenance_schema(config):
    class ProvenanceSession:
        def __init__(self, emit):
            self.emit = emit
            self.samples = 0

        async def accept_pcm(self, frame):
            self.samples += len(frame) // 2

        async def finish(self):
            await self.emit(CaptionDelta(0, self.samples, "预览字幕", kind="preview"))
            await self.emit(CaptionDelta(0, self.samples, "流式终稿", segment_id=1, kind="final_token_stream"))
            await self.emit(Caption(0, self.samples, "流式终稿。", segment_id=1))

        async def aclose(self):
            pass

    class ProvenanceBackend(Fake):
        async def open(self, emit, *, record=None):
            return ProvenanceSession(emit)

    with client(config, ProvenanceBackend()) as (c, _), websocket(c) as ws:
        sid = start(ws)["session_id"]
        ws.send_bytes(bytes(2048))
        ws.send_json(FIXTURE["finish"])
        d_prev = ws.receive_json()
        jsonschema.validate(d_prev, SCHEMA)
        assert d_prev["delta_kind"] == "preview"
        d_stream = ws.receive_json()
        jsonschema.validate(d_stream, SCHEMA)
        assert d_stream["delta_kind"] == "final_token_stream"
        cap = ws.receive_json()
        jsonschema.validate(cap, SCHEMA)
        assert cap["text_zh"] == "流式终稿。"
        fin = ws.receive_json()
        assert fin["type"] == "finished"


def test_length_limit_translation_not_emitted_over_websocket(config):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from subtitle_service import local_pipeline as lp

    class TruncatingTranslator:
        def __init__(self):
            self.calls = 0
            self.last_translate_meta = {}

        def translate(self, _sess, _text_ja, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                self.last_translate_meta = {"stop_reason": "length_limit", "valid": False, "gen_tokens": 256}
                return "截断的中文译文"
            self.last_translate_meta = {"stop_reason": "eos", "valid": True, "gen_tokens": 4}
            return "完整中文。"

    class StubBackend(Fake):
        def __init__(self):
            super().__init__()
            self.uses_ane_asr = False
            self.uses_gpu_scheduler = False
            self.uses_speech_cpp_asr = False
            self.profile = SimpleNamespace(asr=SimpleNamespace(max_segment_s=0.0, overlap_ms=350, draft_interval_s=0.0))
            self.translator = TruncatingTranslator()
            self.vad_pool = ThreadPoolExecutor(max_workers=1)
            self.asr_pool = ThreadPoolExecutor(max_workers=1)
            self.mt_pool = ThreadPoolExecutor(max_workers=1)

        async def open(self, emit, *, record=None):
            sess = lp.LocalSession(self, object(), lp._NoopSession(), emit, record)
            sess._enqueue_segment(lp.RecognizedSegment(1, 0, 1600, "テスト一"))
            sess._enqueue_segment(lp.RecognizedSegment(2, 1600, 3200, "テスト二"))

            async def _accept(_frame):
                pass

            async def _finish():
                await sess.pending.put(None)
                if sess.mt_task is not None:
                    await sess.mt_task

            sess.accept_pcm = _accept
            sess.finish = _finish
            return sess

        async def aclose(self):
            self.vad_pool.shutdown()
            self.asr_pool.shutdown()
            self.mt_pool.shutdown()

    backend = StubBackend()
    try:
        with client(config, backend) as (c, _), websocket(c) as ws:
            start(ws)
            ws.send_bytes(bytes(6400))
            ws.send_json(FIXTURE["finish"])
            cap = ws.receive_json()
            jsonschema.validate(cap, SCHEMA)
            assert cap["type"] == "caption"
            assert cap["text_zh"] == "完整中文。"
            fin = ws.receive_json()
            assert fin["type"] == "finished"
    finally:
        backend.vad_pool.shutdown()
        backend.asr_pool.shutdown()
        backend.mt_pool.shutdown()


def test_r1_delta_then_length_limit_emits_discard_and_advances_seq_for_next_cue(config):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from subtitle_service import local_pipeline as lp

    class DeltaAwareTranslator:
        def __init__(self):
            self.calls = 0
            self.last_translate_meta = {}

        def translate(self, _sess, _text_ja, **kwargs):
            self.calls += 1
            on_delta = kwargs.get("on_delta")
            if self.calls <= 2:
                if on_delta is not None:
                    on_delta(f"截断第{self.calls}句前两字")
                self.last_translate_meta = {"stop_reason": "length_limit", "valid": False, "gen_tokens": 256}
                return "截断的超长文本"
            if on_delta is not None:
                on_delta("下一句短前")
            self.last_translate_meta = {"stop_reason": "eos", "valid": True, "gen_tokens": 6}
            return "下一句完整中文。"

    class StubBackend(Fake):
        def __init__(self):
            super().__init__()
            self.uses_ane_asr = False
            self.uses_gpu_scheduler = False
            self.uses_speech_cpp_asr = False
            self.profile = SimpleNamespace(asr=SimpleNamespace(max_segment_s=0.0, overlap_ms=350, draft_interval_s=0.0))
            self.translator = DeltaAwareTranslator()
            self.vad_pool = ThreadPoolExecutor(max_workers=1)
            self.asr_pool = ThreadPoolExecutor(max_workers=1)
            self.mt_pool = ThreadPoolExecutor(max_workers=1)

        async def open(self, emit, *, record=None):
            sess = lp.LocalSession(self, object(), lp._NoopSession(), emit, record)
            enqueued = False

            async def _accept(_frame):
                nonlocal enqueued
                if not enqueued:
                    enqueued = True
                    sess._enqueue_segment(lp.RecognizedSegment(1, 0, 1600, "テスト一"))
                    sess._enqueue_segment(lp.RecognizedSegment(2, 1600, 3200, "テスト二"))
                    sess._enqueue_segment(lp.RecognizedSegment(3, 3200, 4800, "テスト三"))

            async def _finish():
                await sess.pending.put(None)
                if sess.mt_task is not None:
                    await sess.mt_task

            sess.accept_pcm = _accept
            sess.finish = _finish
            return sess

        async def aclose(self):
            self.vad_pool.shutdown()
            self.asr_pool.shutdown()
            self.mt_pool.shutdown()

    backend = StubBackend()
    try:
        with client(config, backend) as (c, _), websocket(c) as ws:
            start(ws)
            ws.send_bytes(bytes(6400))
            ws.send_bytes(bytes(6400))
            ws.send_json(FIXTURE["finish"])
            ev1 = ws.receive_json()
            ev2 = ws.receive_json()
            ev3 = ws.receive_json()
            ev4 = ws.receive_json()
            ev5 = ws.receive_json()
            ev6 = ws.receive_json()
            ev7 = ws.receive_json()
            for ev in (ev1, ev2, ev3, ev4, ev5, ev6, ev7):
                jsonschema.validate(ev, SCHEMA)
            assert ev1["type"] == "caption_delta" and ev1["seq"] == 1
            assert ev2 == {"type": "caption_discard", "session_id": ev1["session_id"], "seq": 1, "reason": "length_limit"}
            assert ev3["type"] == "caption_delta" and ev3["seq"] == 2
            assert ev4 == {"type": "caption_discard", "session_id": ev1["session_id"], "seq": 2, "reason": "length_limit"}
            assert ev5["type"] == "caption_delta" and ev5["seq"] == 3 and ev5["text_zh"] == "下一句短前"
            assert ev6["type"] == "caption" and ev6["seq"] == 3 and ev6["text_zh"] == "下一句完整中文。"
            assert ev7["type"] == "finished"
    finally:
        backend.vad_pool.shutdown()
        backend.asr_pool.shutdown()
        backend.mt_pool.shutdown()


def test_r1_gateway_filter_with_active_delta_emits_discard(config):
    class FilteredAfterDeltaSession:
        def __init__(self, emit):
            self.emit = emit
            self.samples = 0

        async def accept_pcm(self, frame):
            self.samples += len(frame) // 2

        async def finish(self):
            await self.emit(CaptionDelta(0, self.samples, "先显示预览", kind="preview"))
            await self.emit(Caption(0, self.samples, "カタカナ混入"))
            await self.emit(Caption(0, self.samples, "恢复正常中文。"))

        async def aclose(self):
            pass

    class B(Fake):
        async def open(self, emit, *, record=None):
            return FilteredAfterDeltaSession(emit)

    with client(config, B()) as (c, _), websocket(c) as ws:
        start(ws)
        ws.send_bytes(bytes(2048))
        ws.send_json(FIXTURE["finish"])
        d1 = ws.receive_json()
        w1 = ws.receive_json()
        disc = ws.receive_json()
        cap = ws.receive_json()
        fin = ws.receive_json()
        for ev in (d1, w1, disc, cap, fin):
            jsonschema.validate(ev, SCHEMA)
        assert d1["type"] == "caption_delta" and d1["seq"] == 1
        assert w1["type"] == "warning" and w1["code"] == "translation_invalid"
        assert disc["type"] == "caption_discard" and disc["seq"] == 1 and disc["reason"] == "translation_invalid"
        assert cap["type"] == "caption" and cap["seq"] == 2 and cap["text_zh"] == "恢复正常中文。"
        assert fin["type"] == "finished"


def test_r3_backpressure_drains_within_deadline_and_handles_finish_or_disconnect(config, monkeypatch):
    monkeypatch.setattr(app, "QUEUE_MAX_BYTES", FRAME_BYTES := 6400)
    monkeypatch.setattr(app, "QUEUE_TIMEOUT", 0.35)

    class PacedBackend(Fake):
        def __init__(self, delay_s):
            super().__init__(block=delay_s)
            self.received_frames = 0

        async def open(self, emit, *, record=None):
            sess = FakeSession(self, emit)
            orig = sess.accept_pcm

            async def _accept(frame):
                self.received_frames += 1
                await orig(frame)

            sess.accept_pcm = _accept
            return sess

    # Case 1: queue full + subsequent frames arrive AND finish arrives while draining within deadline -> succeeds cleanly
    b_ok = PacedBackend(0.06)
    with client(config, b_ok) as (c, _), websocket(c) as ws:
        start(ws)
        for _ in range(3):
            ws.send_bytes(bytes(FRAME_BYTES))
        ws.send_json(FIXTURE["finish"])
        captions = []
        while True:
            msg = ws.receive_json()
            if msg["type"] == "finished":
                assert msg["accepted_samples"] == 3 * 3200
                break
            captions.append(msg)
        assert b_ok.received_frames == 3

    # Case 2: queue never drains within deadline -> overloaded
    monkeypatch.setattr(app, "QUEUE_TIMEOUT", 0.05)
    b_slow = PacedBackend(0.5)
    with client(config, b_slow) as (c, _), websocket(c) as ws:
        start(ws)
        ws.send_bytes(bytes(FRAME_BYTES))
        ws.send_bytes(bytes(FRAME_BYTES))
        ws.send_bytes(bytes(FRAME_BYTES))
        assert_error(ws, "overloaded", 1013)

    # Case 3: client disconnects while backpressured -> closes immediately without waiting for QUEUE_TIMEOUT
    monkeypatch.setattr(app, "QUEUE_TIMEOUT", 2.0)
    b_hang = PacedBackend(1.5)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        orig_port = config.server.port
        config.server.port = port
        srv = uvicorn.Server(
            uvicorn.Config(
                app.create_app(config, TOKEN, {"reazon-hy": b_hang}),
                log_level="error",
                ws="websockets-sansio",
            )
        )
        t = Thread(target=srv.run, kwargs={"sockets": [listener]}, daemon=True)
        t.start()
        dl = time.monotonic() + 3.0
        while not srv.started:
            assert time.monotonic() < dl
            time.sleep(0.01)

        async def _disconnect_under_backpressure():
            uri = f"ws://127.0.0.1:{port}/v1/captions"
            async with connect(uri, origin=ORIGIN, proxy=None) as ws:
                await ws.send(json.dumps(FIXTURE["start"]))
                json.loads(await ws.recv())
                for _ in range(3):
                    await ws.send(bytes(FRAME_BYTES))
                await asyncio.sleep(0.05)
            dl_close = time.monotonic() + 1.0
            while b_hang.closed != 1 and time.monotonic() < dl_close:
                await asyncio.sleep(0.01)
            assert b_hang.closed == 1

        try:
            t0 = time.monotonic()
            asyncio.run(_disconnect_under_backpressure())
            assert (time.monotonic() - t0) < 1.2
        finally:
            config.server.port = orig_port
            srv.should_exit = True
            t.join(4)
            assert not t.is_alive()


def test_w1_background_exception_after_delta_emits_caption_discard_before_error(config):
    class ErrorAfterDeltaSession:
        def __init__(self, emit):
            self.emit = emit
            self.samples = 0

        async def accept_pcm(self, frame):
            self.samples += len(frame) // 2

        async def finish(self):
            await self.emit(CaptionDelta(0, self.samples, "正在翻译的预告", kind="preview"))
            await self.emit(BackendError("backend_error"))

        async def aclose(self):
            pass

    from subtitle_service.backend import BackendError

    class B(Fake):
        async def open(self, emit, *, record=None):
            return ErrorAfterDeltaSession(emit)

    with client(config, B()) as (c, _), websocket(c) as ws:
        start(ws)
        ws.send_bytes(bytes(2048))
        ws.send_json(FIXTURE["finish"])
        d1 = ws.receive_json()
        disc = ws.receive_json()
        err = ws.receive_json()
        jsonschema.validate(d1, SCHEMA)
        jsonschema.validate(disc, SCHEMA)
        assert d1["type"] == "caption_delta" and d1["seq"] == 1
        assert disc == {
            "type": "caption_discard",
            "session_id": d1["session_id"],
            "seq": 1,
            "reason": "backend_error",
        }
        assert err == {"type": "error", "code": "backend_error", "session_id": d1["session_id"]}
        with pytest.raises(WebSocketDisconnect) as close_exc:
            ws.receive_json()
        assert close_exc.value.code == 1011


def test_w1_background_exception_after_final_caption_does_not_discard(config):
    from subtitle_service.backend import BackendError

    class ErrorAfterCaptionSession:
        def __init__(self, emit):
            self.emit = emit
            self.samples = 0

        async def accept_pcm(self, frame):
            self.samples += len(frame) // 2

        async def finish(self):
            await self.emit(CaptionDelta(0, self.samples, "预告", kind="preview"))
            await self.emit(Caption(0, self.samples, "已终结字幕。"))
            await self.emit(BackendError("backend_error"))

        async def aclose(self):
            pass

    class B(Fake):
        async def open(self, emit, *, record=None):
            return ErrorAfterCaptionSession(emit)

    with client(config, B()) as (c, _), websocket(c) as ws:
        start(ws)
        ws.send_bytes(bytes(2048))
        ws.send_json(FIXTURE["finish"])
        d1 = ws.receive_json()
        cap = ws.receive_json()
        err = ws.receive_json()
        assert d1["type"] == "caption_delta" and d1["seq"] == 1
        assert cap["type"] == "caption" and cap["seq"] == 1
        assert err == {"type": "error", "code": "backend_error", "session_id": d1["session_id"]}


def test_w1_disconnect_after_delta_records_terminal_unreachable(config, tmp_path, monkeypatch):
    trace_p = tmp_path / "trace_disconnect.jsonl"
    monkeypatch.setenv("SUBTITLE_BENCH_TRACE", str(trace_p))

    class HangAfterDeltaSession:
        def __init__(self, emit):
            self.emit = emit
            self.samples = 0

        async def accept_pcm(self, frame):
            self.samples += len(frame) // 2
            await self.emit(CaptionDelta(0, self.samples, "断连前预告", kind="preview"))

        async def finish(self):
            await asyncio.sleep(2.0)

        async def aclose(self):
            pass

    class B(Fake):
        async def open(self, emit, *, record=None):
            return HangAfterDeltaSession(emit)

    b = B()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        orig_port = config.server.port
        config.server.port = port
        srv = uvicorn.Server(
            uvicorn.Config(
                app.create_app(config, TOKEN, {"reazon-hy": b}),
                log_level="error",
                ws="websockets-sansio",
            )
        )
        t = Thread(target=srv.run, kwargs={"sockets": [listener]}, daemon=True)
        t.start()
        dl = time.monotonic() + 3.0
        while not srv.started:
            assert time.monotonic() < dl
            time.sleep(0.01)

        async def _client_flow():
            uri = f"ws://127.0.0.1:{port}/v1/captions"
            async with connect(uri, origin=ORIGIN, proxy=None) as ws:
                await ws.send(json.dumps(FIXTURE["start"]))
                json.loads(await ws.recv())  # ready
                await ws.send(bytes(2048))
                ev = json.loads(await ws.recv())
                assert ev["type"] == "caption_delta"
            # Wait for backend disconnect handling to flush trace
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if trace_p.is_file() and "terminal_unreachable" in trace_p.read_text(encoding="utf-8"):
                    break
                await asyncio.sleep(0.02)

        try:
            asyncio.run(_client_flow())
            events = [json.loads(line) for line in trace_p.read_text(encoding="utf-8").splitlines() if line.strip()]
            stages = [e["stage"] for e in events]
            assert "ws_delta_sent" in stages
            assert "terminal_unreachable" in stages
            assert "ws_discard_sent" not in stages
        finally:
            config.server.port = orig_port
            srv.should_exit = True
            t.join(4)
            assert not t.is_alive()


def test_w1_gateway_unaligned_rejection_rolls_back_history_and_kv(config):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from subtitle_service import local_pipeline as lp
    from engine.tests.test_mt_cache_contract import _build_fake_translator

    tr, tok, backing, _ = _build_fake_translator(
        context_turns=4,
        outputs_by_input={
            "テスト一": "第一句中文。",
            "テスト二": "错位这句中文。",
            "テスト三": "第三句中文。",
        },
    )

    class StubBackend(Fake):
        def __init__(self):
            super().__init__()
            self.uses_ane_asr = False
            self.uses_gpu_scheduler = False
            self.uses_speech_cpp_asr = False
            self.profile = SimpleNamespace(asr=SimpleNamespace(max_segment_s=0.0, overlap_ms=350, draft_interval_s=0.0))
            self.translator = tr
            self.vad_pool = ThreadPoolExecutor(max_workers=1)
            self.asr_pool = ThreadPoolExecutor(max_workers=1)
            self.mt_pool = ThreadPoolExecutor(max_workers=1)
            self.mt_session = None

        async def open(self, emit, *, record=None):
            mt_sess = tr.new_session()
            self.mt_session = mt_sess
            sess = lp.LocalSession(self, object(), mt_sess, emit, record)
            enqueued = False

            async def _accept(_frame):
                nonlocal enqueued
                if not enqueued:
                    enqueued = True
                    sess._enqueue_segment(lp.RecognizedSegment(1, 0, 1600, "テスト一"))
                    # Segment 2 intentionally exceeds accepted audio span (2048 bytes == 1024 samples; wait 1 frame of 6400 bytes == 3200 samples!)
                    sess._enqueue_segment(lp.RecognizedSegment(2, 1600, 999999, "テスト二"))
                    sess._enqueue_segment(lp.RecognizedSegment(3, 1600, 3200, "テスト三"))

            async def _finish():
                await sess.pending.put(None)
                if sess.mt_task is not None:
                    await sess.mt_task

            sess.accept_pcm = _accept
            sess.finish = _finish
            return sess

        async def aclose(self):
            self.vad_pool.shutdown()
            self.asr_pool.shutdown()
            self.mt_pool.shutdown()

    backend = StubBackend()
    observed_histories = []
    orig_commit = tr.commit_pending
    orig_rollback = tr.rollback_pending

    def spy_commit(pending=None):
        ok = orig_commit(pending)
        observed_histories.append(("commit", list(backend.mt_session.history), len(backing)))
        return ok

    def spy_rollback(pending=None):
        orig_rollback(pending)
        observed_histories.append(("rollback", list(backend.mt_session.history), len(backing)))

    tr.commit_pending = spy_commit
    tr.rollback_pending = spy_rollback

    try:
        with client(config, backend) as (c, _), websocket(c) as ws:
            start(ws)
            ws.send_bytes(bytes(6400))  # accepted == 3200 samples
            ws.send_json(FIXTURE["finish"])
            msgs = []
            while True:
                ev = ws.receive_json()
                msgs.append(ev)
                if ev["type"] == "finished":
                    break
            types = [m["type"] for m in msgs]
            assert "warning" in types
            warn = next(m for m in msgs if m["type"] == "warning")
            assert warn["code"] == "adapter_unaligned"
            captions = [m for m in msgs if m["type"] == "caption"]
            assert [m["text_zh"] for m in captions] == ["第一句中文。", "第三句中文。"]
            # Commit-only history & KV length before session.close() confirm segment 2 rolled back cleanly!
            commit_records = [(h, blen) for kind, h, blen in observed_histories if kind == "commit"]
            rollback_records = [(h, blen) for kind, h, blen in observed_histories if kind == "rollback"]
            assert commit_records[0][0] == [("テスト一", "第一句中文。")]
            assert commit_records[1][0] == [("テスト一", "第一句中文。"), ("テスト三", "第三句中文。")]
            assert any(h == [("テスト一", "第一句中文。")] and blen == commit_records[0][1] for h, blen in rollback_records)
    finally:
        backend.vad_pool.shutdown()
        backend.asr_pool.shutdown()
        backend.mt_pool.shutdown()


def test_w1_terminal_send_failure_after_delta_records_terminal_unreachable(tmp_path):
    trace_p = tmp_path / "trace_send_fail.jsonl"

    class BrokenWs:
        def __init__(self):
            self.calls = 0

        async def send_json(self, data):
            self.calls += 1
            if data.get("type") == "caption":
                raise WebSocketDisconnect(1006)

    async def _exercise():
        conn = app.Connection(BrokenWs(), str(trace_p))
        conn.session_id = "s-broken"
        conn.accepted = 3200
        conn.active = True
        try:
            await conn.emit(CaptionDelta(0, 1600, "断开前预告", 1, kind="preview"))
            assert conn.delta_active is True
            with pytest.raises(WebSocketDisconnect):
                await conn.emit(Caption(0, 1600, "断开时终稿。", 1))
            assert conn.delta_active is False
            assert conn.seq == 1
        finally:
            conn.close_trace()

    asyncio.run(_exercise())
    events = [json.loads(line) for line in trace_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    stages = [e["stage"] for e in events]
    assert "ws_delta_sent" in stages
    assert "terminal_unreachable" in stages
    assert "ws_sent" not in stages


@pytest.mark.parametrize("mode", [
    "recovered", "ordinary", "invalid", "cancelled", "no_speech", "untimed_retry",
    "padding_retry", "untimed_draft", "bgm", "different_owner", "disabled",
    "unseen_recovered", "unseen_no_speech", "unseen_untimed", "unseen_tail",
    "unseen_natural", "unseen_bgm",
])
def test_empty_overlap_verification_websocket(config, mode):
    """Exercise the real LocalSession workers, streaming callback and gateway via PCM ingress."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    from types import SimpleNamespace

    import numpy as np

    from subtitle_service import local_pipeline as lp

    calls = []
    translations = []
    next_watermarks = []
    unseen = mode.startswith("unseen_")
    follows = mode in ("recovered", "ordinary") or unseen

    class Recognizer:
        last_decode_meta = {}

        def _get_speech_gate(self):
            return SimpleNamespace(has_speech=lambda pcm: mode not in ("no_speech", "unseen_no_speech"))

        def decode(self, pcm, *, start_sample=0, dedup_before_sample=0,
                   decoding_override=None, end_before_sample=None, **kwargs):
            calls.append((decoding_override, start_sample, dedup_before_sample, end_before_sample))
            self.last_decode_meta = {"backend": "ane", "last_token_end_sample": 0}
            if decoding_override == "greedy":
                self.last_decode_meta["last_token_end_sample"] = 2400 if mode != "untimed_draft" else 0
                return "古い草稿の文章です。"
            if start_sample == 4800:
                next_watermarks.append((kwargs["prev_last_tok_sample"], kwargs["prev_ja"]))
                self.last_decode_meta["last_token_end_sample"] = 8800
                return "運転します。"
            if end_before_sample is None:
                if mode == "ordinary":
                    self.last_decode_meta["last_token_end_sample"] = 4800
                    return "新しい文章です。"
                if mode in ("bgm", "unseen_bgm"):
                    self.last_decode_meta["bgm_filtered"] = "bgm_low_speech_prob"
                return ""
            assert start_sample == dedup_before_sample == 1600
            assert end_before_sample == 6400
            # No prior-owner audio may enter the independent recognition.
            np.testing.assert_allclose(pcm[:1600], 5000 / 32768, atol=1e-5)
            np.testing.assert_allclose(pcm[1600:], 7000 / 32768, atol=1e-5)
            assert len(pcm) == 4800
            self.last_decode_meta["last_token_end_sample"] = {
                "untimed_retry": 0, "unseen_untimed": 0, "padding_retry": 6400,
            }.get(mode, 4800)
            return "新しい文章です。"

    class Translator:
        last_translate_meta = {}

        def translate_draft(self, session, text, **kwargs):
            assert text == "古い草稿の文章です。"
            return "旧草稿"

        def translate(self, session, text, *, on_delta, **kwargs):
            translations.append(text)
            on_delta("接着" if text == "運転します。" else "新句")
            self.last_translate_meta = {
                "stop_reason": "cancelled" if mode == "cancelled" else "eos",
                "valid": mode not in ("invalid", "cancelled"),
            }
            return "接着开车。" if text == "運転します。" else "新句终稿。"

    class Backend(Fake):
        uses_ane_asr = ane_runtime_active = uses_speech_cpp_asr = True
        uses_mlx_asr = uses_gpu_scheduler = False
        _gpu_fallback_lock = Lock()
        profile = SimpleNamespace(asr=SimpleNamespace(
            draft_interval_s=0.4, verify_empty_overlap=mode != "disabled",
        ))
        recognizer = Recognizer()
        translator = Translator()

        async def open(self, emit, *, record=None):
            session = lp.LocalSession(self, object(), lp._NoopSession(), emit, record)
            # Inject only segmentation boundaries, keeping the PCM from the websocket.
            pieces = []

            def push_and_preview(frame, *, draft_interval_s):
                if frame is None:
                    return [], None
                pieces.append(np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768)
                pcm = np.concatenate(pieces)
                if len(pieces) == 1:
                    return [], None if unseen else lp._DraftSnapshot(0, 3200, pcm, 1600)
                if len(pieces) == 2:
                    owner = 2000 if mode == "different_owner" else 1600
                    reason = "energy_valley" if follows or mode == "different_owner" else "vad_tail"
                    if mode in ("unseen_tail", "unseen_natural"):
                        reason = "vad_tail" if mode == "unseen_tail" else "vad_natural"
                    return [lp._EmittedChunk(0, pcm, owner, reason)], None
                assert follows and len(pieces) == 3
                return [lp._EmittedChunk(4800, pcm[4800:], 6400, "vad_tail")], None

            session.segmenter.push_and_preview = push_and_preview
            return session

    backend = Backend()

    async def exchange(port):
        uri = f"ws://127.0.0.1:{port}/v1/captions"
        async with asyncio.timeout(3), connect(uri, origin=ORIGIN, proxy=None) as ws:
            await ws.send(json.dumps(FIXTURE["start"]))
            ready = json.loads(await ws.recv())
            assert ready["type"] == "ready"
            await ws.send(np.repeat([3000, 5000], 1600).astype("<i2").tobytes())
            preview = None
            if not unseen:
                preview = json.loads(await ws.recv())
                jsonschema.validate(preview, SCHEMA)
                assert preview["type"] == "caption_delta"
                assert preview["session_id"] == ready["session_id"]
                assert preview["seq"] == 1
                assert preview["delta_kind"] == "preview"
                assert preview["text_zh"] == "旧草稿"

            await ws.send(np.full(3200, 7000, dtype="<i2").tobytes())
            if follows:
                await ws.send(np.full(3200, 9000, dtype="<i2").tobytes())
            await ws.send(json.dumps(FIXTURE["finish"]))
            messages = []
            while True:
                message = json.loads(await ws.recv())
                jsonschema.validate(message, SCHEMA)
                messages.append(message)
                if message["type"] == "finished":
                    assert message["accepted_samples"] == (9600 if follows else 6400)
                    with pytest.raises(ConnectionClosed) as exc:
                        await ws.recv()
                    assert exc.value.rcvd.code == 1000
                    return ready["session_id"], preview, messages

    with (ThreadPoolExecutor(max_workers=1) as backend.asr_pool,
          ThreadPoolExecutor(max_workers=1) as backend.mt_pool,
          ThreadPoolExecutor(max_workers=1) as backend.vad_pool,
          socket.socket() as listener):
        listener.bind(("127.0.0.1", 0))
        config.server.port = port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(
            app.create_app(config, TOKEN, {"reazon-hy": backend}),
            log_level="error", ws="websockets-sansio",
        ))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 3
            while not server.started:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            sid, preview, messages = asyncio.run(exchange(port))
        finally:
            server.should_exit = True
            thread.join(4)
            assert not thread.is_alive()

    cues = [m for m in messages if m["type"] in ("caption_delta", "caption", "caption_discard")]
    assert all(m["session_id"] == sid for m in cues)
    if unseen:
        assert preview is None
        recovered = mode == "unseen_recovered"
        expected = [
            ("caption_delta", "新句", 1),
            ("caption", "新句终稿。", 1),
        ] if recovered else []
        next_seq = 2 if recovered else 1
        expected.extend([
            ("caption_delta", "接着", next_seq),
            ("caption", "接着开车。", next_seq),
        ])
        assert [(m["type"], m["text_zh"], m["seq"]) for m in cues] == expected
        assert all(m.get("delta_kind") == "final_token_stream"
                   for m in cues if m["type"] == "caption_delta")
        assert next_watermarks == [(0, "新しい文章です。" if recovered else "")]
        assert translations == (["新しい文章です。", "運転します。"] if recovered else ["運転します。"])
        expected_calls = [(None, 0, 1600, None)]
        if mode in ("unseen_recovered", "unseen_untimed"):
            expected_calls.append((None, 1600, 1600, 6400))
        expected_calls.append((None, 4800, 6400, None))
        assert calls == expected_calls
        return
    if follows:
        assert next_watermarks == [(0 if mode == "recovered" else 4800, "新しい文章です。")]
        assert [(m["type"], m["text_zh"], m["seq"]) for m in cues[2:]] == [
            ("caption_delta", "接着", preview["seq"] + 1),
            ("caption", "接着开车。", preview["seq"] + 1),
        ]
        assert translations.pop() == "運転します。"
        assert calls.pop() == (None, 4800, 6400, None)
        cues = cues[:2]
    reaches_mt = mode in ("recovered", "ordinary", "invalid", "cancelled")
    if reaches_mt:
        assert cues[0]["type"] == "caption_delta"
        assert cues[0]["delta_kind"] == "final_token_stream"
        assert cues[0]["text_zh"] == "新句"
        assert translations == ["新しい文章です。"]
    else:
        assert translations == []
    assert [m["type"] for m in cues] == (
        ["caption_delta", "caption" if follows else "caption_discard"]
        if reaches_mt else ["caption_discard"]
    )
    assert all(m["seq"] == preview["seq"] and m["session_id"] == sid for m in cues)
    if follows:
        assert cues[-1]["text_zh"] == "新句终稿。"
    expected_retry = mode in ("recovered", "invalid", "cancelled", "untimed_retry", "padding_retry")
    assert calls == [
        ("greedy", 0, 1600, None),
        (None, 0, 2000 if mode == "different_owner" else 1600, None),
    ] + ([(None, 1600, 1600, 6400)] if expected_retry else [])
