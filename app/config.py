from dataclasses import dataclass, field
import math
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    storage_dir: Path = Path(__file__).resolve().parent.parent / ".runtime"
    max_upload_bytes: int = 100 * 1024 * 1024
    max_duration_seconds: float = 60
    analysis_fps: int = 2
    max_sources: int = 20
    source_stale_after_ms: int = 5000
    source_stop_timeout_s: float = 10.0
    stream_analysis_fps: float | None = field(default_factory=lambda: (
        float(os.environ["EMOTION_STREAM_FPS"]) if "EMOTION_STREAM_FPS" in os.environ else None
    ))

    def __post_init__(self):
        value = self.stream_analysis_fps
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("EMOTION_STREAM_FPS must be finite and positive.")

    @property
    def streaming_fps(self) -> float:
        return self.analysis_fps if self.stream_analysis_fps is None else self.stream_analysis_fps
