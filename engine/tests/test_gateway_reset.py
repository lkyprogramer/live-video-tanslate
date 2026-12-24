import asyncio
import json
import socket
from threading import Thread
import time

import pytest
import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedOK

from subtitle_service import app
from subtitle_service.backend import Caption, CaptionDelta
from test_gateway import Fake, FIXTURE, ORIGIN, TOKEN, config


class ResetSession:
    def __init__(self, emit, mode):
        self.emit = emit
        self.mode = mode
        self.consumed = 0
        self.finished = False
        self.closed = False

    async def accept_pcm(self, frame):
        self.consumed += len(frame) // 2
        await self.emit(CaptionDelta(0, self.consumed, "先看这个"))
        if self.mode in ("terminal", "terminal_inflight"):
            await self.emit(Caption(0, self.consumed, "先看这个。"))
        if self.mode not in ("finish", "cancel_drain"):
            await asyncio.Event().wait()

    async def finish(self):
        self.finished = True
        if self.mode == "finish":
            await self.emit(Caption(0, self.consumed, "先看这个。"))
        else:
            await asyncio.Event().wait()

    async def aclose(self):
        # A stale callback during shutdown must never leak a cue.
        assert await self.emit(Caption(0, self.consumed, "过期字幕。")) is False
        self.closed = True


class ResetBackend(Fake):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.sessions = []

    async def open(self, emit, *, record=None):
        session = ResetSession(emit, self.mode)
        self.sessions.append(session)
        return session


@pytest.mark.parametrize("mode", ["empty", "delta", "terminal", "terminal_inflight", "delta_inflight", "backpressure", "cancel_drain", "finish"])
def test_cancel_wire_terminal_and_lease(config, mode, monkeypatch):
    backend = ResetBackend(mode)
    original_send = app.Connection.send
    queued_callbacks = []

    async def delayed_send(self, type_, **data):
        await original_send(self, type_, **data)
        if (mode, type_) in (("terminal_inflight", "caption"), ("delta_inflight", "caption_delta")):
            # Delivery is already on the wire but bookkeeping has not run.
            # Another callback waits for the same write lock during cancellation.
            queued_callbacks.append(asyncio.create_task(
                self.emit(Caption(0, 3200, "过期字幕。"))
            ))
            await asyncio.sleep(.15)

    monkeypatch.setattr(app.Connection, "send", delayed_send)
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
            async with asyncio.timeout(5):
                async with connect(uri, origin=ORIGIN, proxy=None) as old:
                    await old.send(json.dumps(FIXTURE["start"]))
                    sid = json.loads(await old.recv())["session_id"]
                    if mode != "empty":
                        await old.send(bytes(6400))
                        delta = json.loads(await old.recv())
                        assert (delta["type"], delta["seq"], delta["session_id"]) == ("caption_delta", 1, sid)
                    if mode in ("terminal", "terminal_inflight"):
                        assert json.loads(await old.recv())["type"] == "caption"
                    if mode == "backpressure":
                        for _ in range(app.QUEUE_FRAMES + 1):
                            await old.send(bytes(6400))
                    if mode == "finish":
                        await old.send(json.dumps(FIXTURE["finish"]))
                        assert json.loads(await old.recv())["type"] == "caption"
                    else:
                        if mode == "cancel_drain":
                            await old.send(json.dumps(FIXTURE["finish"]))
                            while not backend.sessions[0].finished:
                                await asyncio.sleep(.01)
                        await old.send(json.dumps(FIXTURE["cancel"]))
                    if mode in ("delta", "delta_inflight", "backpressure", "cancel_drain"):
                        assert json.loads(await old.recv()) == {
                            "type": "caption_discard", "seq": 1, "session_id": sid, "reason": "cancelled",
                        }
                    expected = (app.QUEUE_FRAMES + 1) * 3200 if mode == "backpressure" else (
                        0 if mode == "empty" else 3200
                    )
                    assert json.loads(await old.recv()) == {
                        "type": "finished", "session_id": sid, "accepted_samples": expected,
                    }
                    with pytest.raises(ConnectionClosedOK):
                        await old.recv()
                    if mode in ("terminal_inflight", "delta_inflight"):
                        assert len(queued_callbacks) == 1
                        assert queued_callbacks[0].done() and queued_callbacks[0].result() is False
                    if mode != "finish":
                        assert backend.sessions[0].closed
                        assert backend.sessions[0].finished == (mode == "cancel_drain")
                        assert backend.sessions[0].consumed == (0 if mode == "empty" else 3200)
                        async with connect(uri, origin=ORIGIN, proxy=None) as new:
                            await new.send(json.dumps(FIXTURE["start"]))
                            assert json.loads(await new.recv())["type"] == "ready"

        try:
            asyncio.run(exercise())
        finally:
            server.should_exit = True
            thread.join(4)
            assert not thread.is_alive()
