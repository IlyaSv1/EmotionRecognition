import asyncio
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from app.analysis import Analyzer
from app.config import Settings
from app.schemas import APIError, JobStatus, JobView, VideoInfo

logger = logging.getLogger(__name__)
MANAGED_FILE = re.compile(r"(?:video|result)_[0-9a-f]{32}\.(?:mp4|json)$")


@dataclass
class VideoRecord:
    path: Path
    info: VideoInfo


class JobService:
    def __init__(self, settings: Settings, analyzer: Analyzer):
        self.settings = settings
        self.analyzer = analyzer
        self.videos: dict[UUID, VideoRecord] = {}
        self.jobs: dict[UUID, JobView] = {}
        self.queue: asyncio.Queue[tuple[UUID, UUID] | None] = asyncio.Queue()

    def prepare_storage(self) -> None:
        root = self.settings.storage_dir
        root.mkdir(parents=True, exist_ok=True)
        # Удаляются только файлы с собственными UUID-именами, без рекурсивного удаления.
        for path in root.iterdir():
            if path.is_file() and MANAGED_FILE.fullmatch(path.name):
                path.unlink()

    def video_path(self, video_id: UUID) -> Path:
        return self.settings.storage_dir / f"video_{video_id.hex}.mp4"

    def result_path(self, job_id: UUID, extension: str) -> Path:
        return self.settings.storage_dir / f"result_{job_id.hex}.{extension}"

    def create_job(self, video_id: UUID) -> JobView:
        job = JobView(job_id=uuid4())
        self.jobs[job.job_id] = job
        self.queue.put_nowait((job.job_id, video_id))
        return job

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            item = await self.queue.get()
            try:
                if item is None:
                    return
                job_id, video_id = item
                job = self.jobs[job_id]
                video = self.videos[video_id]
                job.status = JobStatus.PROCESSING
                output = self.result_path(job_id, "mp4")

                def progress(count: int, target: JobView = job) -> None:
                    # Callback привязан к конкретной задаче, в том числе при поздних вызовах.
                    loop.call_soon_threadsafe(setattr, target, "processed_frames", count)

                try:
                    result = await asyncio.to_thread(
                        self.analyzer.analyze, video.path, output, job_id, video.info,
                        self.settings.analysis_fps, progress,
                    )
                    if result.job_id != job_id or not output.is_file() or output.stat().st_size == 0:
                        raise RuntimeError("Анализатор не сформировал результат задачи.")
                    await asyncio.to_thread(
                        self.result_path(job_id, "json").write_text,
                        result.model_dump_json(), encoding="utf-8",
                    )
                    job.processed_frames = job.total_frames = len(result.frames)
                    job.result_url = f"/api/jobs/{job_id}/result"
                    job.video_url = f"/api/jobs/{job_id}/video"
                    job.status = JobStatus.COMPLETED
                except Exception:
                    logger.exception("Ошибка анализа задачи %s", job_id)
                    output.unlink(missing_ok=True)
                    self.result_path(job_id, "json").unlink(missing_ok=True)
                    job.error = APIError(code="ANALYSIS_FAILED", message="Не удалось обработать видео.")
                    job.status = JobStatus.FAILED
            finally:
                self.queue.task_done()
