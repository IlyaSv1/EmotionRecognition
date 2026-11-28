import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from importlib import import_module
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.analysis import Analyzer, VideoAnalyzer
from app.config import Settings
from app.inference import SerializedPredict, model_predict
from app.media import MediaError, inspect_video
from app.schemas import AnalysisResult, JobCreate, JobCreated, JobStatus, JobView, VideoCreated
from app.service import JobService, VideoRecord
from app.source_api import router as sources_router
from app.sources import SourceService, SourceServiceError
from app.stream_types import Predict, StreamRuntimeProtocol


def fail(status: int, code: str, message: str) -> None:
    raise HTTPException(status, detail={"code": code, "message": message})


def _stream_runtime(predict: Predict) -> StreamRuntimeProtocol | None:
    try:
        module = import_module("app.streaming")
    except ModuleNotFoundError as exc:
        if exc.name != "app.streaming":
            raise
        return None
    return module.StreamRuntime(predict)


def create_app(
    settings: Settings | None = None, analyzer: Analyzer | None = None, *,
    predict: Predict | None = None,
    runtime_factory: Callable[[Predict], StreamRuntimeProtocol | None] | None = None,
) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        shared_predict = SerializedPredict(predict if predict is not None else model_predict)
        selected = analyzer if analyzer is not None else await asyncio.to_thread(VideoAnalyzer, shared_predict)
        service = JobService(settings, selected)
        await asyncio.to_thread(service.prepare_storage)
        application.state.service = service
        runtime = await asyncio.to_thread(runtime_factory or _stream_runtime, shared_predict)
        sources = SourceService(settings, service.videos, runtime)
        application.state.sources = sources
        worker = asyncio.create_task(service.run())
        try:
            yield
        finally:
            try:
                await sources.close()
            finally:
                # Дождаться уже принятых задач перед остановкой; состояния не сохраняются.
                await service.queue.join()
                service.queue.put_nowait(None)
                await worker

    application = FastAPI(title="EmotionRecognition API", version="0.2.0", lifespan=lifespan)
    application.include_router(sources_router)

    @application.exception_handler(SourceServiceError)
    async def source_error(request: Request, exc: SourceServiceError):
        return JSONResponse(status_code=exc.status, content={"detail": {"code": exc.code, "message": str(exc)}})

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if request.url.path.startswith("/api/sources"):
            # Стандартный 422 включает input, где может находиться RTSP-пароль.
            errors = [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()]
            return JSONResponse(status_code=422, content={"detail": errors})
        return await request_validation_exception_handler(request, exc)

    @application.get("/api/health", tags=["Service"])
    async def health():
        return {"status": "ok"}

    @application.post("/api/videos", status_code=201, response_model=VideoCreated, tags=["Videos"])
    async def upload_video(file: UploadFile = File(...)):
        service: JobService = application.state.service
        video_id = uuid4()
        path = service.video_path(video_id)
        saved = False
        try:
            if Path(file.filename or "").suffix.lower() != ".mp4":
                fail(415, "UNSUPPORTED_FORMAT", "Выберите файл MP4 с кодеком H.264.")
            if file.size is not None and file.size > settings.max_upload_bytes:
                fail(413, "FILE_TOO_LARGE", "Размер файла не должен превышать 100 МиБ.")

            def save_and_inspect():
                size = 0
                with path.open("wb") as output:
                    while chunk := file.file.read(1024 * 1024):
                        size += len(chunk)
                        if size > settings.max_upload_bytes:
                            raise MediaError(413, "FILE_TOO_LARGE", "Размер файла не должен превышать 100 МиБ.")
                        output.write(chunk)
                if not size:
                    raise MediaError(422, "EMPTY_VIDEO", "Файл видео пуст.")
                return inspect_video(path, settings)

            try:
                info = await asyncio.to_thread(save_and_inspect)
            except MediaError as exc:
                fail(exc.status_code, exc.code, str(exc))
            service.videos[video_id] = VideoRecord(path, info)
            saved = True
            return VideoCreated(video_id=video_id)
        finally:
            if not saved:
                path.unlink(missing_ok=True)
            await file.close()

    @application.post("/api/jobs", status_code=202, response_model=JobCreated, tags=["Jobs"])
    async def create_job(payload: JobCreate):
        service: JobService = application.state.service
        if payload.video_id not in service.videos:
            fail(404, "VIDEO_NOT_FOUND", "Видео не найдено. Загрузите файл заново.")
        job = service.create_job(payload.video_id)
        return JobCreated(job_id=job.job_id)

    def get_job(job_id: UUID) -> JobView:
        job = application.state.service.jobs.get(job_id)
        if job is None:
            fail(404, "JOB_NOT_FOUND", "Задача не найдена.")
        return job

    @application.get("/api/jobs/{job_id}", response_model=JobView, tags=["Jobs"])
    async def job_status(job_id: UUID):
        return get_job(job_id)

    def ready_path(job_id: UUID, extension: str) -> Path:
        if get_job(job_id).status != JobStatus.COMPLETED:
            fail(409, "RESULT_NOT_READY", "Результат еще не готов или обработка завершилась ошибкой.")
        path = application.state.service.result_path(job_id, extension)
        if not path.is_file():
            fail(404, "RESULT_NOT_FOUND", "Файл результата не найден.")
        return path

    @application.get("/api/jobs/{job_id}/result", response_model=AnalysisResult, tags=["Results"])
    async def job_result(job_id: UUID):
        return FileResponse(ready_path(job_id, "json"), media_type="application/json",
                            filename=f"{job_id}.json", content_disposition_type="inline")

    @application.get("/api/jobs/{job_id}/video", tags=["Results"])
    async def job_video(job_id: UUID):
        return FileResponse(ready_path(job_id, "mp4"), media_type="video/mp4",
                            filename=f"{job_id}.mp4", content_disposition_type="inline")

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        application.mount("/static", StaticFiles(directory=static_dir), name="static")

    @application.get("/", include_in_schema=False)
    async def index():
        if (static_dir / "index.html").is_file():
            return FileResponse(static_dir / "index.html")
        return RedirectResponse("/docs")

    return application


app = create_app()
