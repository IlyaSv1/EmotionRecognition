"""Общие типы backend и StreamRuntime (#24/#25), без зависимости от FastAPI."""

from collections.abc import Callable
from enum import StrEnum
from typing import Annotated, Literal, Protocol
from uuid import UUID

import numpy as np
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from app.schemas import FaceResult

SourceKind = Literal["rtsp", "video"]
Predict = Callable[[list[np.ndarray]], list[dict]]


class SourceState(StrEnum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    RECONNECTING = "reconnecting"
    STOPPING = "stopping"
    FAILED = "failed"


class StreamModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class StreamConfig(StreamModel):
    source_id: UUID
    run_id: UUID
    kind: SourceKind
    uri: str = Field(repr=False)
    analysis_fps: float = Field(default=2.0, gt=0)
    decoder_start_timeout_s: float = Field(default=30.0, gt=0)
    connect_timeout_s: float = Field(default=5.0, gt=0)
    read_timeout_s: float = Field(default=5.0, gt=0)


class SourceStats(StreamModel):
    decoded_frames: int = Field(default=0, ge=0)
    selected_frames: int = Field(default=0, ge=0)
    processed_frames: int = Field(default=0, ge=0)
    dropped_frames: int = Field(default=0, ge=0)
    reconnects: int = Field(default=0, ge=0)
    decode_time_ms: float = Field(default=0, ge=0)


class FrameTimings(StreamModel):
    decode_ms: float = Field(default=0, ge=0)
    queue_wait_ms: float = Field(default=0, ge=0)
    detection_ms: float = Field(default=0, ge=0)
    predict_wait_ms: float = Field(default=0, ge=0)
    inference_ms: float = Field(default=0, ge=0)
    preview_ms: float = Field(default=0, ge=0)
    batch_wait_ms: float = Field(default=0, ge=0)
    inference_batch_size: int = Field(default=0, ge=0)


class SourceError(StreamModel):
    code: str
    message: str
    retryable: bool


class EventBase(StreamModel):
    source_id: UUID
    run_id: UUID
    stats: SourceStats = Field(default_factory=SourceStats)


class StreamStateEvent(EventBase):
    type: Literal["state"] = "state"
    state: SourceState


class StreamErrorEvent(EventBase):
    type: Literal["error"] = "error"
    code: Literal["CONNECT_FAILED", "READ_TIMEOUT", "DECODE_FAILED", "INFERENCE_FAILED", "STOP_TIMEOUT"]
    message: str
    retryable: bool


class StreamFrameEvent(EventBase):
    type: Literal["frame"] = "frame"
    sequence: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    media_timestamp_ms: int | None = Field(default=None, ge=0)
    captured_at: AwareDatetime
    received_monotonic_ns: int = Field(ge=0)
    completed_monotonic_ns: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    faces: list[FaceResult] = Field(default_factory=list)
    timings: FrameTimings = Field(default_factory=FrameTimings)
    preview_jpeg: bytes = Field(min_length=4, max_length=1024 * 1024, repr=False)

    @model_validator(mode="after")
    def validate_frame(self):
        if self.completed_monotonic_ns < self.received_monotonic_ns:
            raise ValueError("Завершение обработки предшествует приёму кадра.")
        if not self.preview_jpeg.startswith(b"\xff\xd8") or not self.preview_jpeg.endswith(b"\xff\xd9"):
            raise ValueError("Превью должно содержать JPEG.")
        for face in self.faces:
            x1, y1, x2, y2 = face.bbox
            if not (0 <= x1 < x2 <= self.width and 0 <= y1 < y2 <= self.height):
                raise ValueError("Рамка лица выходит за границы исходного кадра.")
        return self


StreamEvent = Annotated[StreamStateEvent | StreamErrorEvent | StreamFrameEvent, Field(discriminator="type")]
Emit = Callable[[StreamEvent], None]


class StreamRuntimeProtocol(Protocol):
    def start(self, config: StreamConfig, emit: Emit) -> None: ...
    def stop(self, source_id: UUID, run_id: UUID, timeout: float = 10.0) -> None: ...
    def close(self, timeout: float = 10.0) -> None: ...
