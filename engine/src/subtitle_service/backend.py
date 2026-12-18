from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import re
from typing import Protocol
import unicodedata


KANA_RE = re.compile(r"[\u3041-\u309f\u30a1-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
HAN_RE = re.compile(r"[\u3400-\u9fff\U00020000-\U0002fa1f]")


def validate_zh_caption(text: str) -> str | None:
    """Validate normalized Chinese caption text shared across MT commit and WebSocket gateway."""
    value = unicodedata.normalize("NFKC", text).strip()
    if not value or not HAN_RE.search(value) or KANA_RE.search(value) or "hy_place" in value or "<|" in value:
        return None
    return text.strip()


@dataclass(frozen=True)
class Caption:
    start_sample: int
    end_sample: int
    text_zh: str
    segment_id: int | None = None


@dataclass(frozen=True)
class CaptionDelta:
    start_sample: int
    end_sample: int
    text_zh: str
    segment_id: int | None = None
    kind: str | None = None


@dataclass(frozen=True)
class CaptionDiscard:
    start_sample: int
    end_sample: int
    reason: str
    segment_id: int | None = None


@dataclass(frozen=True)
class Warning:
    code: str


class BackendError(Exception):
    def __init__(self, code="backend_error", reason=None):
        self.code = code
        self.reason = reason
        super().__init__(code)


CaptionSink = Callable[[Caption | CaptionDelta | CaptionDiscard | Warning | BackendError], Awaitable[bool | None]]
DiagnosticSink = Callable[..., None]


class SubtitleSession(Protocol):
    async def accept_pcm(self, frame: bytes) -> None: ...
    async def finish(self) -> None: ...
    async def aclose(self) -> None: ...


class SubtitleBackend(Protocol):
    async def warmup(self) -> None: ...
    async def available(self) -> bool: ...
    async def open(self, emit: CaptionSink, *, record: DiagnosticSink | None = None) -> SubtitleSession: ...
    async def aclose(self) -> None: ...
