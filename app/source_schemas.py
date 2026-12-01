"""HTTP-схемы источников. Учётные данные не входят в ответы API."""

from datetime import datetime
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas import FaceResult
from app.stream_types import FrameTimings, SourceError, SourceKind, SourceState, SourceStats


class SourceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str = Field(min_length=1, max_length=100)
    kind: SourceKind
    url: str | None = Field(default=None, repr=False)
    video_id: UUID | None = None

    @field_validator("name", mode="before")
    @classmethod
    def trim_name(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("url")
    @classmethod
    def validate_url(cls, value):
        if value is None:
            return value
        try:
            parsed = urlsplit(value)
            valid = (parsed.scheme.lower() in {"rtsp", "rtsps"} and parsed.hostname
                     and not parsed.fragment and not any(c.isspace() or ord(c) < 32 for c in value)
                     and "\\" not in value)
            port = parsed.port
            if not valid or port == 0:
                raise ValueError
        except ValueError:
            raise ValueError("Укажите корректный RTSP/RTSPS URL с адресом узла.") from None
        return value

    @model_validator(mode="after")
    def validate_source(self):
        if self.kind == "rtsp" and (self.url is None or self.video_id is not None):
            raise ValueError("Для RTSP укажите только url.")
        if self.kind == "video" and (self.video_id is None or self.url is not None):
            raise ValueError("Для видео укажите только video_id загруженного файла.")
        return self


class SourceFrameResult(BaseModel):
    source_id: UUID
    run_id: UUID
    sequence: int
    timestamp_ms: int
    media_timestamp_ms: int | None
    captured_at: datetime
    processed_at: datetime
    processing_latency_ms: float
    timings: FrameTimings = Field(default_factory=FrameTimings)
    width: int
    height: int
    faces: list[FaceResult]
    preview_url: str


class SourceView(BaseModel):
    source_id: UUID
    name: str
    kind: SourceKind
    state: SourceState
    run_id: UUID | None
    analysis_fps: float
    error: SourceError | None
    result_age_ms: int | None
    stale: bool
    stats: SourceStats
    latest_result: SourceFrameResult | None


class SourceList(BaseModel):
    items: list[SourceView]
