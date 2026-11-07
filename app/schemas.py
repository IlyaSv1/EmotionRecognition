from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class APIError(BaseModel):
    code: str
    message: str


class VideoCreated(BaseModel):
    video_id: UUID


class JobCreate(BaseModel):
    video_id: UUID


class JobCreated(BaseModel):
    job_id: UUID
    status: JobStatus = JobStatus.QUEUED


class JobView(BaseModel):
    job_id: UUID
    status: JobStatus = JobStatus.QUEUED
    processed_frames: int = 0
    total_frames: int | None = None
    result_url: str | None = None
    video_url: str | None = None
    error: APIError | None = None


class VideoInfo(BaseModel):
    width: int
    height: int
    duration_ms: int


class FaceResult(BaseModel):
    bbox: tuple[int, int, int, int]
    emotion: Literal["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]
    confidence: float = Field(ge=0, le=1)


class FrameResult(BaseModel):
    timestamp_ms: int
    faces: list[FaceResult] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    job_id: UUID
    schema_version: str = "1.0"
    analysis_mode: Literal["stub", "model"]
    video: VideoInfo
    analysis_fps: int
    frames: list[FrameResult]
