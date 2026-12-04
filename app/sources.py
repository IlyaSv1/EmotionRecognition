"""Реестр источников: изменения состояния выполняются в HTTP event loop."""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from uuid import UUID, uuid4

from pydantic import TypeAdapter, ValidationError

from app.config import Settings
from app.service import VideoRecord
from app.source_schemas import SourceCreate, SourceFrameResult, SourceView
from app.stream_types import (
    SourceError, SourceKind, SourceState, SourceStats, StreamConfig,
    StreamErrorEvent, StreamEvent, StreamFrameEvent, StreamRuntimeProtocol,
)

logger = logging.getLogger(__name__)
EVENT_ADAPTER = TypeAdapter(StreamEvent)
ACTIVE_STATES = {SourceState.STARTING, SourceState.RUNNING, SourceState.RECONNECTING}
ERROR_MESSAGES = {
    "CONNECT_FAILED": "Не удалось подключиться к источнику.",
    "READ_TIMEOUT": "Нет новых кадров от источника.",
    "DECODE_FAILED": "Не удалось прочитать видео источника.",
    "INFERENCE_FAILED": "Не удалось выполнить распознавание для источника.",
    "STOP_TIMEOUT": "Остановка источника не подтверждена. Повторите остановку.",
}


class SourceServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass
class SourceRecord:
    source_id: UUID
    name: str
    kind: SourceKind
    uri: str = field(repr=False)
    state: SourceState = SourceState.STOPPED
    run_id: UUID | None = None
    error: SourceError | None = None
    stats: SourceStats = field(default_factory=SourceStats)
    latest_result: SourceFrameResult | None = None
    preview_jpeg: bytes | None = field(default=None, repr=False)
    received_monotonic_ns: int | None = None
    needs_stop: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    stop_task: asyncio.Task | None = field(default=None, repr=False)


class SourceService:
    def __init__(self, settings: Settings, videos: dict[UUID, VideoRecord], runtime: StreamRuntimeProtocol | None):
        self.settings = settings
        self.videos = videos
        self.runtime = runtime
        self.sources: dict[UUID, SourceRecord] = {}
        self.loop = asyncio.get_running_loop()
        self.closing = False

    def get(self, source_id: UUID) -> SourceRecord:
        record = self.sources.get(source_id)
        if record is None:
            raise SourceServiceError(404, "SOURCE_NOT_FOUND", "Источник не найден.")
        return record

    def create(self, payload: SourceCreate) -> SourceView:
        if self.closing:
            raise SourceServiceError(503, "SERVICE_STOPPING", "Сервер завершает работу.")
        if len(self.sources) >= self.settings.max_sources:
            raise SourceServiceError(409, "SOURCE_LIMIT_REACHED", "Достигнут лимит источников.")
        if payload.kind == "video":
            video = self.videos.get(payload.video_id)
            if video is None or not video.path.is_file():
                raise SourceServiceError(404, "VIDEO_NOT_FOUND", "Видео не найдено. Загрузите файл заново.")
            uri = str(video.path.resolve())
        else:
            uri = payload.url
        record = SourceRecord(uuid4(), payload.name, payload.kind, uri)
        self.sources[record.source_id] = record
        return self.view(record)

    def view(self, record: SourceRecord) -> SourceView:
        age = None if record.received_monotonic_ns is None else max(
            0, (time.monotonic_ns() - record.received_monotonic_ns) // 1_000_000,
        )
        return SourceView(
            source_id=record.source_id, name=record.name, kind=record.kind,
            state=record.state, run_id=record.run_id, analysis_fps=self.settings.streaming_fps,
            error=record.error, result_age_ms=age,
            stale=age is None or age > self.settings.source_stale_after_ms or record.state != SourceState.RUNNING,
            stats=record.stats, latest_result=record.latest_result,
        )

    async def start(self, source_id: UUID) -> SourceView:
        record = self.get(source_id)
        async with record.lock:
            self.get(source_id)
            if self.closing:
                raise SourceServiceError(503, "SERVICE_STOPPING", "Сервер завершает работу.")
            if record.state in ACTIVE_STATES:
                return self.view(record)
            if record.state == SourceState.STOPPING or record.needs_stop:
                raise SourceServiceError(409, "SOURCE_BUSY", "Сначала дождитесь подтверждённой остановки источника.")
            if self.runtime is None:
                raise SourceServiceError(503, "RUNTIME_NOT_AVAILABLE", "Потоковая обработка пока недоступна в этой сборке.")
            if record.kind == "video" and not Path(record.uri).is_file():
                raise SourceServiceError(404, "VIDEO_NOT_FOUND", "Видео не найдено. Загрузите файл заново.")
            record.run_id = uuid4()
            record.state = SourceState.STARTING
            record.error = None
            record.stats = SourceStats()
            record.latest_result = record.preview_jpeg = record.received_monotonic_ns = None
            record.needs_stop = True
            config = StreamConfig(source_id=record.source_id, run_id=record.run_id,
                                  kind=record.kind, uri=record.uri, analysis_fps=self.settings.streaming_fps)
            try:
                await asyncio.to_thread(self.runtime.start, config, self.emit)
            except Exception:
                # Текст исключения может содержать RTSP URL/пароль, поэтому не журналируется.
                record.state = SourceState.FAILED
                record.error = SourceError(code="CONNECT_FAILED", message=ERROR_MESSAGES["CONNECT_FAILED"], retryable=False)
                logger.warning("Не удалось запустить источник %s", source_id)
            return self.view(record)

    async def stop(self, source_id: UUID) -> SourceView:
        record = self.get(source_id)
        async with record.lock:
            self.get(source_id)
            if record.state in {SourceState.STOPPED, SourceState.STOPPING}:
                return self.view(record)
            if not record.needs_stop:
                record.state = SourceState.STOPPED
                return self.view(record)
            record.state = SourceState.STOPPING
            record.stop_task = asyncio.create_task(self._finish_stop(record))
            return self.view(record)

    async def _finish_stop(self, record: SourceRecord) -> None:
        try:
            await asyncio.to_thread(self.runtime.stop, record.source_id, record.run_id,
                                    timeout=self.settings.source_stop_timeout_s)
        except Exception:
            record.state = SourceState.FAILED
            record.error = SourceError(code="STOP_TIMEOUT", message=ERROR_MESSAGES["STOP_TIMEOUT"], retryable=False)
            logger.warning("Не подтверждена остановка источника %s", record.source_id)
        else:
            record.state = SourceState.STOPPED
            record.needs_stop = False
            record.error = None

    async def delete(self, source_id: UUID) -> None:
        record = self.get(source_id)
        async with record.lock:
            self.get(source_id)
            if record.state not in {SourceState.STOPPED, SourceState.FAILED} or record.needs_stop:
                raise SourceServiceError(409, "SOURCE_BUSY", "Перед удалением остановите источник.")
            del self.sources[source_id]

    def preview(self, source_id: UUID, run_id: UUID, sequence: int) -> bytes:
        record = self.get(source_id)
        if record.run_id is not None and record.run_id != run_id:
            raise SourceServiceError(409, "PREVIEW_REPLACED", "Доступен новый запуск источника. Обновите список источников.")
        if record.latest_result is None:
            raise SourceServiceError(409, "PREVIEW_NOT_READY", "Кадр ещё не получен.")
        if record.run_id != run_id or record.latest_result.sequence != sequence:
            raise SourceServiceError(409, "PREVIEW_REPLACED", "Доступен более новый кадр. Обновите список источников.")
        return record.preview_jpeg

    def emit(self, event: StreamEvent) -> None:
        """Callback из runtime: фиксирует снимок и передаёт его в HTTP event loop."""
        if self.closing:
            return
        try:
            snapshot = EVENT_ADAPTER.validate_python(event).model_copy(deep=True)
        except ValidationError:
            logger.warning("Отклонено некорректное событие видеомодуля")
            return
        try:
            self.loop.call_soon_threadsafe(self._accept_event, snapshot)
        except RuntimeError:
            # Позднее событие при уже закрытом loop.
            return

    def _accept_event(self, event: StreamEvent) -> None:
        record = self.sources.get(event.source_id)
        if self.closing or record is None or record.run_id != event.run_id:
            return
        if record.state == SourceState.STOPPING:
            if event.type == "state":
                self._update_stats(record, event.stats)
            return
        if record.state == SourceState.FAILED:
            # Runtime может сначала сообщить failed, а затем подробности ошибки.
            # STOP_TIMEOUT нельзя снять поздним событием: требуется подтверждённый stop.
            if isinstance(event, StreamErrorEvent) and not event.retryable and not record.needs_stop:
                record.error = SourceError(code=event.code, message=ERROR_MESSAGES[event.code], retryable=False)
                record.needs_stop = event.code == "STOP_TIMEOUT"
                self._update_stats(record, event.stats)
            return
        if record.state not in ACTIVE_STATES:
            return
        if isinstance(event, StreamFrameEvent):
            if record.latest_result is not None and event.sequence <= record.latest_result.sequence:
                return
            if event.completed_monotonic_ns > time.monotonic_ns():
                return
            record.latest_result = SourceFrameResult(
                source_id=record.source_id, run_id=record.run_id, sequence=event.sequence,
                timestamp_ms=event.timestamp_ms, media_timestamp_ms=event.media_timestamp_ms,
                captured_at=event.captured_at.astimezone(timezone.utc), processed_at=datetime.now(timezone.utc),
                processing_latency_ms=(event.completed_monotonic_ns - event.received_monotonic_ns) / 1_000_000,
                timings=event.timings,
                width=event.width, height=event.height, faces=event.faces,
                preview_url=f"/api/sources/{record.source_id}/preview?run_id={record.run_id}&sequence={event.sequence}",
            )
            record.preview_jpeg = event.preview_jpeg
            record.received_monotonic_ns = event.received_monotonic_ns
        elif isinstance(event, StreamErrorEvent):
            record.error = SourceError(code=event.code, message=ERROR_MESSAGES[event.code], retryable=event.retryable)
            record.state = SourceState.RECONNECTING if event.retryable else SourceState.FAILED
            if not event.retryable:
                # STOP_TIMEOUT не подтверждает освобождение обработчика.
                record.needs_stop = event.code == "STOP_TIMEOUT"
        else:
            allowed = {
                SourceState.STARTING: {SourceState.STARTING, SourceState.RUNNING, SourceState.RECONNECTING, SourceState.FAILED},
                SourceState.RUNNING: {SourceState.RUNNING, SourceState.RECONNECTING, SourceState.FAILED},
                SourceState.RECONNECTING: {SourceState.RECONNECTING, SourceState.RUNNING, SourceState.FAILED},
            }
            if event.state not in allowed[record.state]:
                return
            record.state = event.state
            if record.state == SourceState.RUNNING:
                record.error = None
            elif record.state == SourceState.FAILED:
                record.needs_stop = False
                if record.error is None:
                    record.error = SourceError(code="CONNECT_FAILED", message=ERROR_MESSAGES["CONNECT_FAILED"], retryable=False)
                else:
                    record.error = record.error.model_copy(update={"retryable": False})
                    record.needs_stop = record.error.code == "STOP_TIMEOUT"
        self._update_stats(record, event.stats)

    @staticmethod
    def _update_stats(record: SourceRecord, stats: SourceStats) -> None:
        # Снимки счётчиков разных рабочих потоков могут прийти не по порядку.
        record.stats = SourceStats(**{
            key: max(getattr(record.stats, key), value)
            for key, value in stats.model_dump().items()
        })

    async def close(self) -> None:
        self.closing = True
        for record in list(self.sources.values()):
            if record.needs_stop:
                await self.stop(record.source_id)
        await asyncio.gather(*(record.stop_task for record in self.sources.values() if record.stop_task is not None))
        if self.runtime is not None:
            try:
                await asyncio.to_thread(self.runtime.close, timeout=self.settings.source_stop_timeout_s)
            except Exception:
                logger.warning("Не подтверждено завершение видеомодуля")
