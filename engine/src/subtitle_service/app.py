import asyncio
from contextlib import asynccontextmanager, suppress
import hmac
import json
import logging
import os
import threading
import time
from uuid import uuid4

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import Response

from .backend import (
    BackendError,
    Caption,
    CaptionDelta,
    CaptionDiscard,
    HAN_RE as HAN,
    KANA_RE as KANA,
    SubtitleBackend,
    Warning,
    validate_zh_caption,
)
from .config import Settings

log = logging.getLogger(__name__)
FRAME_BYTES = 6400
ALLOWED_FULL_FRAMES = frozenset({2048, FRAME_BYTES})
QUEUE_FRAMES = 20
QUEUE_MAX_BYTES = QUEUE_FRAMES * FRAME_BYTES
QUEUE_TIMEOUT = 1
DRAIN_TIMEOUT = 8
CLOSE_CODES = {
    "unauthorized": 4401,
    "invalid_message": 4400, "unsupported_version": 4400,
    "invalid_audio": 4400, "unknown_profile": 4400,
    "busy": 1013, "overloaded": 1013,
}
AUDIO = {"format": "s16le", "sample_rate": 16000, "channels": 1}


def control(text):
    if text is None or len(text) > 4096:
        raise BackendError("invalid_message")
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):
        raise BackendError("invalid_message") from None
    if not isinstance(obj, dict):
        raise BackendError("invalid_message")
    return obj


def matches(secret, supplied):
    return isinstance(supplied, str) and supplied.isascii() and hmac.compare_digest(secret, supplied)


def chinese(text):
    return validate_zh_caption(text)


class Connection:
    _FLUSH_STAGES = frozenset({
        "ready",
        "ws_sent",
        "ws_delta_sent",
        "ws_discard_sent",
        "terminal_unreachable",
        "gateway_filtered",
        "asr_end",
        "mt_end",
    })

    def __init__(self, ws, trace_path):
        self.ws = ws
        self.trace_path = trace_path
        self.session_id = None
        self.accepted = 0
        self.seq = 0
        self.delta_active = False
        self.last_end = 0
        self.active = False
        self.cancelled = False
        self.write_lock = asyncio.Lock()
        self.failure = asyncio.get_running_loop().create_future()
        self._trace_lock = threading.Lock()
        self._trace_file = None

    def record(self, stage, **fields):
        if not self.trace_path:
            return
        line = json.dumps({"t": time.monotonic(), "stage": stage,
                           "session_id": self.session_id, **fields}, ensure_ascii=False) + "\n"
        with self._trace_lock:
            if self._trace_file is None:
                self._trace_file = open(self.trace_path, "a", encoding="utf-8", buffering=8192)
            self._trace_file.write(line)
            if stage in self._FLUSH_STAGES:
                self._trace_file.flush()

    def close_trace(self):
        with self._trace_lock:
            if self._trace_file is not None:
                with suppress(OSError):
                    self._trace_file.flush()
                    self._trace_file.close()
                self._trace_file = None

    async def send(self, type_, **data):
        if self.session_id is not None:
            data["session_id"] = self.session_id
        await self.ws.send_json({"type": type_, **data})

    async def _send_terminal(
        self,
        type_: str,
        unreachable_reason: str,
        *,
        trace_stage: str,
        trace_fields: dict,
        commit_end_sample: int | None = None,
        **payload,
    ) -> None:
        next_seq = self.seq + 1
        was_delta = self.delta_active
        try:
            await self.send(type_, seq=next_seq, **payload)
        except (WebSocketDisconnect, OSError, RuntimeError):
            if was_delta:
                self.seq = next_seq
                self.delta_active = False
                if self.trace_path:
                    self.record("terminal_unreachable", seq=next_seq, reason=unreachable_reason)
            raise
        self.seq = next_seq
        if commit_end_sample is not None:
            self.last_end = commit_end_sample
        self.delta_active = False
        if self.trace_path:
            self.record(trace_stage, seq=next_seq, **trace_fields)

    async def discard_active_on_error(self, reason: str) -> bool:
        async with self.write_lock:
            if not self.delta_active:
                return False
            seq = self.seq + 1
            self.seq = seq
            self.delta_active = False
            try:
                await self.send("caption_discard", seq=seq, reason=reason)
            except (WebSocketDisconnect, OSError, RuntimeError):
                if self.trace_path:
                    self.record("terminal_unreachable", seq=seq, reason=reason)
                return False
            if self.trace_path:
                self.record("ws_discard_sent", seq=seq, reason=reason)
            return True

    async def emit(self, item) -> bool | None:
        async with self.write_lock:
            if not self.active:
                return False if isinstance(item, Caption) else None
            # A caller may be cancelled while a WebSocket send is already in flight.
            # Keep the lock until delivery and its cue bookkeeping agree.
            delivery = asyncio.create_task(self._emit_locked(item))
            try:
                return await asyncio.shield(delivery)
            except asyncio.CancelledError:
                await delivery
                raise

    async def _emit_locked(self, item) -> bool | None:
        if not self.active:
            return False if isinstance(item, Caption) else None
        if isinstance(item, BackendError):
            if not self.failure.done():
                self.failure.set_result(item)
            return None
        if isinstance(item, Warning):
            await self.send("warning", code=item.code)
            return None
        if isinstance(item, CaptionDelta):
            text = chinese(item.text_zh)
            if text is None:
                return None
            if not (0 <= item.start_sample < item.end_sample <= self.accepted):
                return None
            self.delta_active = True
            extra = {"delta_kind": item.kind} if item.kind is not None else {}
            await self.send("caption_delta", seq=self.seq + 1, start_sample=item.start_sample,
                            end_sample=item.end_sample, text_zh=text, **extra)
            if self.trace_path:
                self.record("ws_delta_sent", seq=self.seq + 1, segment_id=item.segment_id,
                            start_sample=item.start_sample, end_sample=item.end_sample,
                            delta_kind=item.kind or "unknown", text_zh=text)
            return None
        if isinstance(item, CaptionDiscard):
            if not self.delta_active:
                return None
            reason = item.reason or "invalid"
            await self._send_terminal(
                "caption_discard",
                reason,
                trace_stage="ws_discard_sent",
                trace_fields={
                    "reason": reason,
                    "segment_id": item.segment_id,
                    "start_sample": item.start_sample,
                    "end_sample": item.end_sample,
                },
                reason=reason,
            )
            return None
        text = chinese(item.text_zh)
        span = {"segment_id": item.segment_id, "start_sample": item.start_sample,
                "end_sample": item.end_sample} if self.trace_path else {}
        if text is None:
            if self.trace_path:
                self.record("gateway_filtered", code="translation_invalid", text_zh=item.text_zh, **span)
            await self.send("warning", code="translation_invalid")
            if self.delta_active:
                await self._send_terminal(
                    "caption_discard",
                    "translation_invalid",
                    trace_stage="ws_discard_sent",
                    trace_fields={"reason": "translation_invalid", **span},
                    reason="translation_invalid",
                )
            return False
        if not (0 <= item.start_sample < item.end_sample <= self.accepted and item.end_sample >= self.last_end):
            if self.trace_path:
                self.record("gateway_filtered", code="adapter_unaligned", text_zh=text, **span)
            await self.send("warning", code="adapter_unaligned")
            if self.delta_active:
                await self._send_terminal(
                    "caption_discard",
                    "adapter_unaligned",
                    trace_stage="ws_discard_sent",
                    trace_fields={"reason": "adapter_unaligned", **span},
                    reason="adapter_unaligned",
                )
            return False
        await self._send_terminal(
            "caption",
            "caption_send_failed",
            trace_stage="ws_sent",
            trace_fields={"text_zh": text, **span},
            commit_end_sample=item.end_sample,
            start_sample=item.start_sample,
            end_sample=item.end_sample,
            text_zh=text,
        )
        return True

    async def stream(self, session):
        queue = asyncio.Queue()
        queue_bytes = 0
        space_available = asyncio.Event()
        space_available.set()
        finishing = asyncio.Event()

        async def admit(frame):
            nonlocal queue_bytes
            while queue_bytes + len(frame) > QUEUE_MAX_BYTES:
                space_available.clear()
                await space_available.wait()
            if self.cancelled:
                return
            queue_bytes += len(frame)
            queue.put_nowait(frame)
            if queue_bytes >= QUEUE_MAX_BYTES:
                space_available.clear()
            self.accepted += len(frame) // 2
            if self.trace_path:
                self.record("pcm_accepted", end_sample=self.accepted)

        def request_cancel(message):
            if message.get("bytes") is None and control(message.get("text")) == {"type": "cancel"}:
                self.cancelled = True
                self.active = False
                return True
            return False

        async def read():
            short_tail = False
            buffered_msg = None
            following = None
            try:
                while True:
                    if buffered_msg is not None:
                        message = buffered_msg
                        buffered_msg = None
                    elif following is not None:
                        message = await following
                        following = None
                    else:
                        message = await self.ws.receive()
                    if message["type"] == "websocket.disconnect":
                        raise WebSocketDisconnect(message["code"])
                    if request_cancel(message):
                        return
                    if finishing.is_set():
                        raise BackendError("invalid_message")
                    frame = message.get("bytes")
                    if frame is None:
                        if control(message.get("text")) != {"type": "finish"}:
                            raise BackendError("invalid_message")
                        finishing.set()
                        if queue.empty():
                            queue.put_nowait(None)
                        continue
                    if short_tail or not 2 <= len(frame) <= FRAME_BYTES or len(frame) % 2:
                        raise BackendError("invalid_audio")
                    short_tail = len(frame) not in ALLOWED_FULL_FRAMES
                    if queue_bytes + len(frame) <= QUEUE_MAX_BYTES:
                        await admit(frame)
                        continue
                    # Backpressure: keep listening for disconnect while honoring the full QUEUE_TIMEOUT deadline.
                    # Buffer at most one normal following frame/finish instead of aborting early.
                    deadline_at = time.monotonic() + QUEUE_TIMEOUT
                    pending = asyncio.create_task(admit(frame))
                    try:
                        while True:
                            remaining = deadline_at - time.monotonic()
                            if remaining <= 0:
                                raise BackendError("overloaded")
                            wait_set = [pending]
                            if buffered_msg is None:
                                if following is None:
                                    following = asyncio.create_task(self.ws.receive())
                                wait_set.append(following)
                            done, _ = await asyncio.wait(
                                wait_set, timeout=remaining,
                                return_when=asyncio.FIRST_COMPLETED)
                            if following is not None and following in done:
                                next_msg = following.result()
                                following = None
                                if next_msg["type"] == "websocket.disconnect":
                                    raise WebSocketDisconnect(next_msg["code"])
                                if request_cancel(next_msg):
                                    return
                                buffered_msg = next_msg
                                if pending not in done:
                                    continue
                            if pending in done:
                                pending.result()
                                break
                            raise BackendError("overloaded")
                    finally:
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)
            finally:
                if following is not None:
                    following.cancel()
                    await asyncio.gather(following, return_exceptions=True)

        async def process():
            nonlocal queue_bytes
            consumed = 0
            while not self.cancelled and not (finishing.is_set() and queue.empty()):
                frame = await queue.get()
                if frame is None or self.cancelled:
                    break
                queue_bytes = max(0, queue_bytes - len(frame))
                if queue_bytes < QUEUE_MAX_BYTES:
                    space_available.set()
                await session.accept_pcm(frame)
                if self.trace_path:
                    consumed += len(frame) // 2
                    self.record("pcm_consumed", end_sample=consumed)
            if not self.cancelled:
                await session.finish()

        async def deadline():
            await finishing.wait()
            await asyncio.sleep(DRAIN_TIMEOUT)
            raise BackendError("drain_timeout")

        async def watch_backend():
            raise await self.failure

        tasks = [asyncio.create_task(task()) for task in (read, deadline, watch_backend, process)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                if task in done and not self.cancelled:
                    task.result()
        finally:
            self.active = False
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def create_app(config: Settings, token: str, backends: dict[str, SubtitleBackend]) -> FastAPI:
    state = "starting"
    leased = False
    host = f"127.0.0.1:{config.server.port}"
    origin = config.server.allowed_origin
    trace_path = os.environ.get("SUBTITLE_BENCH_TRACE")

    async def warmup():
        nonlocal state
        try:
            await backends[config.default_profile_id].warmup()
        except Exception:
            state = "unavailable"
            log.error("default_backend_warmup_failed")
        else:
            state = "ready"

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(warmup())
        try:
            yield
        finally:
            await task
            for backend in backends.values():
                await backend.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=["GET"],
                       allow_headers=["Authorization"])

    @app.middleware("http")
    async def restrict(request: Request, next_handler):
        if request.headers.getlist("host") != [host] or request.headers.getlist("origin") not in ([], [origin]):
            return Response(status_code=403)
        return await next_handler(request)

    @app.get("/v1/health")
    async def health():
        return JSONResponse({"status": state}, status_code=200 if state == "ready" else 503)

    @app.get("/v1/profiles")
    async def profiles(request: Request):
        if not matches(f"Bearer {token}", request.headers.get("authorization")):
            return JSONResponse({"code": "unauthorized"}, status_code=401)
        entries = []
        for key, profile in config.profiles.items():
            if profile.enabled:
                available = (state == "ready" or key != config.default_profile_id) and await backends[key].available()
                entries.append({"id": key, "label": profile.label, "available": available})
        return {"default_profile_id": config.default_profile_id, "profiles": entries}

    @app.websocket("/v1/captions")
    async def captions(ws: WebSocket):
        nonlocal leased
        if ws.headers.getlist("host") != [host] or ws.headers.getlist("origin") != [origin]:
            await ws.close(code=1008)
            return
        await ws.accept()
        connection = Connection(ws, trace_path)
        owns_lease = False
        session = None
        try:
            try:
                message = await asyncio.wait_for(ws.receive(), 2)
            except TimeoutError:
                raise BackendError("invalid_message") from None
            if message["type"] == "websocket.disconnect":
                return
            start = control(message.get("text"))
            if start.keys() != {"type", "version", "profile_id", "token", "audio"} or start["type"] != "start":
                raise BackendError("invalid_message")
            if not matches(token, start["token"]):
                raise BackendError("unauthorized")
            if type(start["version"]) is not int or start["version"] != 1:
                raise BackendError("unsupported_version")
            audio = start["audio"]
            if audio != AUDIO or any(type(audio[key]) is not int for key in ("sample_rate", "channels")):
                raise BackendError("invalid_audio")
            key = start["profile_id"]
            if not isinstance(key, str) or key not in config.profiles:
                raise BackendError("unknown_profile")
            if not config.profiles[key].enabled:
                raise BackendError("profile_unavailable", "disabled")
            if state != "ready" and key == config.default_profile_id:
                raise BackendError("profile_unavailable", "not_ready")
            if leased:
                raise BackendError("busy")
            leased = owns_lease = True
            async with asyncio.timeout(18):
                session = await backends[key].open(connection.emit, record=connection.record if trace_path else None)
            connection.session_id = uuid4().hex
            await connection.send("ready", version=1, profile_id=key, language="zh-Hans")
            if trace_path:
                connection.record("ready", profile_id=key)
            connection.active = True
            await connection.stream(session)
            if connection.cancelled:
                await connection.discard_active_on_error("cancelled")
                await session.aclose()
                session = None
                leased = owns_lease = False
            elif connection.failure.done() and not connection.failure.cancelled():
                raise connection.failure.result()
            await connection.send("finished", accepted_samples=connection.accepted)
            await ws.close()
        except WebSocketDisconnect:
            async with connection.write_lock:
                if connection.delta_active:
                    connection.seq += 1
                    connection.delta_active = False
                    if trace_path:
                        connection.record("terminal_unreachable", seq=connection.seq, reason="disconnect")
        except Exception as exc:
            error = exc if isinstance(exc, BackendError) else BackendError()
            log.info("session_end code=%s", error.code)
            connection.active = False
            await connection.discard_active_on_error(error.code)
            data = {"code": error.code}
            if error.reason:
                data["reason"] = error.reason
            with suppress(WebSocketDisconnect, OSError, RuntimeError):
                await connection.send("error", **data)
                await ws.close(code=CLOSE_CODES.get(error.code, 1011))
        finally:
            connection.active = False
            try:
                if session is not None:
                    await session.aclose()
            finally:
                connection.close_trace()
                if owns_lease:
                    leased = False

    return app
