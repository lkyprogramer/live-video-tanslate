import os
from pathlib import Path
import re
import secrets
import stat
import tomllib
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ProfileId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,39}$")]
Revision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ServerConfig(StrictModel):
    port: int = Field(default=18765, ge=1024, le=65535)
    allowed_origin: Annotated[str, StringConstraints(pattern=r"^chrome-extension://[a-p]{32}$")]


class AsrConfig(StrictModel):
    type: Literal["reazon_sherpa", "qwen3_asr_mlx", "speech_cpp_nemo"]
    model_revision: Revision | None = None
    model_file: str | None = None
    threads: int = Field(default=2, ge=1, le=10)
    vad_pause_ms: int = Field(default=600, ge=100, le=1500)
    max_segment_s: float = Field(default=0.0, ge=0.0, le=30.0)
    overlap_ms: int = Field(default=350, ge=0, le=1000)
    vad_preroll_ms: int = Field(default=200, ge=0, le=500)
    vad_postroll_ms: int = Field(default=100, ge=0, le=500)
    verify_empty_overlap: bool = False
    pad_ms: int = Field(default=350, ge=0, le=1000)
    decoding: Literal["beam", "greedy", "hybrid"] = "beam"
    device: Literal["cpu", "gpu", "ane"] = "cpu"
    draft_interval_s: float = Field(default=0.0, ge=0.0, le=5.0)

    @model_validator(mode="after")
    def check_source(self):
        if self.type == "speech_cpp_nemo":
            if not self.model_file or "/" in self.model_file or "\\" in self.model_file or ".." in self.model_file:
                raise ValueError("speech_cpp_nemo requires a safe model_file basename")
        elif self.model_revision is None:
            raise ValueError(f"{self.type} requires model_revision")
        return self


class MtConfig(StrictModel):
    type: Literal["hy_mt2_mlx", "qwen3_mt_mlx", "hy_mt3_mlx"]
    model_revision: Revision
    context_turns: int = Field(default=2, ge=0, le=8)
    pass_speaker: bool = False
    glossary: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_glossary(self):
        if self.type == "hy_mt2_mlx" and (self.pass_speaker or self.glossary):
            raise ValueError("hy_mt2_mlx does not support pass_speaker or glossary")
        if len(self.glossary) > 200:
            raise ValueError("glossary supports at most 200 entries")
        for src, dst in self.glossary.items():
            if not src.strip() or not dst.strip() or len(src) > 64 or len(dst) > 64:
                raise ValueError("glossary keys and values must be non-empty strings <= 64 chars")
            if any(ch in src or ch in dst for ch in ("\r", "\n")):
                raise ValueError("glossary entries must not contain newlines")
            if any(ch in src or ch in dst for ch in ("）", ")")):
                raise ValueError("glossary entries must not contain closing parentheses")
        return self


class RefinerConfig(StrictModel):
    type: Literal["cohere_2_0_mlx"] = "cohere_2_0_mlx"
    enabled: bool = False
    model_revision: Revision
    quant_mode: Literal["q4", "q8-q6"] = "q4"
    compute_dtype: Literal["float16", "bfloat16"] = "float16"
    min_window_s: float = Field(default=8.0, ge=4.0, le=20.0)
    max_window_s: float = Field(default=16.0, ge=8.0, le=25.0)
    language: Literal["ja"] = "ja"
    transcript_mode: Literal["verbatim", "clean"] = "verbatim"

    @model_validator(mode="after")
    def check_windows(self):
        if self.min_window_s > self.max_window_s:
            raise ValueError("refiner min_window_s must be <= max_window_s")
        return self


class LocalProfile(StrictModel):
    type: Literal["local_pipeline"]
    label: str = Field(min_length=1, max_length=80)
    enabled: bool = True
    asr: AsrConfig
    mt: MtConfig
    refiner: RefinerConfig | None = None


class WhisperProfile(StrictModel):
    type: Literal["whisperlivekit_ws"]
    label: str = Field(min_length=1, max_length=80)
    enabled: bool = False
    url: str
    token_env: Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")]


Profile = Annotated[LocalProfile | WhisperProfile, Field(discriminator="type")]


class Settings(StrictModel):
    schema_version: Literal[1]
    default_profile_id: ProfileId
    cache_root: str
    server: ServerConfig
    profiles: dict[ProfileId, Profile]

    @model_validator(mode="after")
    def check_profiles(self):
        default = self.profiles.get(self.default_profile_id)
        if not default or not default.enabled:
            raise ValueError("default profile must exist and be enabled")
        for profile in self.profiles.values():
            if isinstance(profile, WhisperProfile):
                url = urlsplit(profile.url)
                if (url.scheme != "ws" or not url.port or url.port == self.server.port
                        or url.netloc != f"127.0.0.1:{url.port}" or url.path != "/asr"
                        or url.query or url.fragment or profile.url != url.geturl()):
                    raise ValueError("WhisperLiveKit must use a separate IPv4 loopback port and /asr")
        return self


def load_settings(path: Path) -> Settings:
    with path.open("rb") as stream:
        config = Settings.model_validate(tomllib.load(stream))
    config.cache_root = str((path.resolve().parent / config.cache_root).resolve())
    return config


def load_token(path: Path, *, create: bool) -> str:
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
                stream.write(secrets.token_urlsafe(32) + "\n")
        except FileExistsError:
            pass
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("token file must be private and owned by the current user")
        token = stream.read(129).strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise ValueError("invalid token file")
    return token
