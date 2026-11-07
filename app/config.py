from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    storage_dir: Path = Path(__file__).resolve().parent.parent / ".runtime"
    max_upload_bytes: int = 100 * 1024 * 1024
    max_duration_seconds: float = 60
    analysis_fps: int = 2
