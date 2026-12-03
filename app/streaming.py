"""Потоковый runtime: изолированные декодеры и общий последовательный исполнитель."""

import logging
import multiprocessing
import os
from multiprocessing import shared_memory
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from uuid import UUID

import cv2
import numpy as np

from app._stream_capture import (
    DECODED, SELECTED, WIDTH, HEIGHT, RECEIVED, UTC_NS, MEDIA_MS, SEQUENCE, capture_source,
    DECODE_NS, FRAME_DECODE_NS,
)
from app.inference import SerializedPredict
from app.schemas import FaceResult
from app.stream_types import (
    Emit, Predict, SourceState, SourceStats, StreamConfig,
    StreamStateEvent, StreamFrameEvent, StreamErrorEvent, FrameTimings,
)
from app.video import FaceDetector, draw_faces

logger = logging.getLogger(__name__)
RETRY_DELAYS = (1.0, 2.0, 4.0, 8.0)
MAX_INFERENCE_FACES = 8


@dataclass
class _Frame:
    image: np.ndarray
    sequence: int
    received_ns: int
    utc_ns: int
    media_ms: int | None
    decode_ns: int = 0


@dataclass
class _Source:
    config: StreamConfig
    emit: Emit
    started_ns: int = field(default_factory=time.monotonic_ns)
    stopped: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    process: object = None
    slot: _Frame | None = None
    busy: bool = False
    state: SourceState = SourceState.STARTING
    stats: SourceStats = field(default_factory=SourceStats)
    failure: str | None = None


@dataclass
class _Work:
    source: _Source
    frame: _Frame
    detection_started: int = 0
    detection_completed: int = 0
    detected: list = field(default_factory=list)


class StreamRuntime:
    def __init__(self, predict: Predict):
        self.batch_size = int(os.environ.get("EMOTION_STREAM_BATCH", "1"))
        self.detector_max_side = int(os.environ.get("EMOTION_DETECTOR_MAX_SIDE", "0"))
        if not 1 <= self.batch_size <= 20 or self.detector_max_side < 0:
            raise ValueError("EMOTION_STREAM_BATCH must be 1..20; EMOTION_DETECTOR_MAX_SIDE must be >= 0.")
        self.predict = predict
        self._context = multiprocessing.get_context("spawn")
        self._condition = threading.Condition(threading.RLock())
        self._sources: dict[UUID, _Source] = {}
        self._rotation: deque[UUID] = deque()
        self._closed = False
        self._worker = threading.Thread(target=self._process_frames, name="stream-inference", daemon=True)
        self._worker.start()

    def start(self, config: StreamConfig, emit: Emit) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("Видеомодуль завершает работу.")
            previous = self._sources.get(config.source_id)
            if previous is not None and self._active(previous):
                if previous.config.run_id == config.run_id and not previous.stopped.is_set():
                    return
                raise RuntimeError("Предыдущий запуск источника ещё не остановлен.")
            source = _Source(config, emit)
            self._sources[config.source_id] = source
            if config.source_id not in self._rotation:
                self._rotation.append(config.source_id)
            source.thread = threading.Thread(
                target=self._supervise, args=(source,),
                name=f"stream-{config.source_id}", daemon=True,
            )
            source.thread.start()

    def stop(self, source_id: UUID, run_id: UUID, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            source = self._sources.get(source_id)
            if source is None or source.config.run_id != run_id:
                return
            self._request_stop(source)
        source.thread.join(max(0.0, deadline - time.monotonic()))
        with self._condition:
            if self._active(source):
                self._send(source, StreamErrorEvent, code="STOP_TIMEOUT",
                           message="Остановка источника не подтверждена.", retryable=False)
                raise TimeoutError("Остановка источника не подтверждена.")
            self._forget_source(source)

    def close(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            self._closed = True
            sources = list(self._sources.values())
            for source in sources:
                self._request_stop(source)
            self._condition.notify_all()
        for source in sources:
            source.thread.join(max(0.0, deadline - time.monotonic()))
        self._worker.join(max(0.0, deadline - time.monotonic()))
        with self._condition:
            if any(self._active(source) for source in sources) or self._worker.is_alive():
                raise TimeoutError("Завершение видеомодуля не подтверждено.")
            self._sources.clear()
            self._rotation.clear()

    @staticmethod
    def _active(source: _Source) -> bool:
        return (source.thread is not None and source.thread.is_alive()) or source.busy or (
            source.process is not None and source.process.is_alive()
        )

    def _request_stop(self, source: _Source) -> None:
        source.stopped.set()
        source.state = SourceState.STOPPING
        self._drop_slot(source)
        self._condition.notify_all()

    def _drop_slot(self, source: _Source) -> None:
        if source.slot is not None:
            self._count(source, dropped_frames=1)
            source.slot = None

    def _forget_source(self, source: _Source) -> None:
        # Старый stop/обработчик не должен удалить новый запуск того же source_id.
        source_id = source.config.source_id
        if self._sources.get(source_id) is source:
            del self._sources[source_id]
            self._rotation.remove(source_id)

    @staticmethod
    def _count(source: _Source, **increments) -> None:
        source.stats = source.stats.model_copy(update={
            key: getattr(source.stats, key) + value for key, value in increments.items()
        })

    @staticmethod
    def _send(source: _Source, event_type, **fields) -> None:
        try:
            source.emit(event_type(source_id=source.config.source_id, run_id=source.config.run_id,
                                   stats=source.stats, **fields))
        except Exception:
            logger.warning("Не удалось передать событие источника %s", source.config.source_id)

    def _state(self, source: _Source, state: SourceState) -> None:
        source.state = state
        self._send(source, StreamStateEvent, state=state)

    def _supervise(self, source: _Source) -> None:
        failures = 0
        heartbeat = 0.0
        try:
            while not source.stopped.is_set():
                with self._condition:
                    self._state(source, SourceState.STARTING if failures == 0 else SourceState.RECONNECTING)
                code, decoded = self._capture_attempt(source)
                if source.stopped.is_set():
                    break
                if decoded:
                    failures = 0
                failures += 1
                if source.config.kind == "video" or failures >= 5:
                    source.failure = code
                    source.stopped.set()
                    break
                with self._condition:
                    self._drop_slot(source)
                    self._state(source, SourceState.RECONNECTING)
                    self._send(source, StreamErrorEvent, code=code,
                               message="Соединение с источником потеряно.", retryable=True)
                deadline = time.monotonic() + RETRY_DELAYS[failures - 1]
                while not source.stopped.wait(0.05) and time.monotonic() < deadline:
                    if time.monotonic() - heartbeat >= 1:
                        with self._condition:
                            self._send(source, StreamStateEvent, state=source.state)
                        heartbeat = time.monotonic()
                if not source.stopped.is_set():
                    with self._condition:
                        self._count(source, reconnects=1)
        except Exception:
            source.failure = "STOP_TIMEOUT" if (
                source.process is not None and source.process.is_alive()
            ) else "DECODE_FAILED"
            source.stopped.set()
            logger.warning("Ошибка обработчика источника %s", source.config.source_id)
        finally:
            with self._condition:
                self._drop_slot(source)
                # Нельзя подтверждать завершение, пока общий исполнитель ещё использует источник.
                while source.busy:
                    self._condition.wait(timeout=0.2)
                if source.process is not None and source.process.is_alive():
                    source.failure = "STOP_TIMEOUT"
                else:
                    # Backend разрешает удаление/новый запуск после терминального события.
                    # К этому моменту runtime уже должен освободить свою запись.
                    self._forget_source(source)
                if source.failure is not None:
                    if source.failure != "STOP_TIMEOUT":
                        self._state(source, SourceState.FAILED)
                    self._send(source, StreamErrorEvent, code=source.failure,
                               message="Обработка источника завершилась ошибкой.", retryable=False)
                else:
                    self._state(source, SourceState.STOPPED)

    def _capture_attempt(self, source: _Source) -> tuple[str, bool]:
        parent, child = self._context.Pipe()
        metadata = self._context.RawArray("q", 10)
        guard = self._context.Lock()
        stopped = self._context.Event()
        process = self._context.Process(
            target=capture_source, args=(source.config, child, metadata, guard, stopped),
            name=f"decoder-{source.config.source_id}", daemon=True,
        )
        memory = None
        memory_shape = None
        opening = False
        opened = False
        decoded = selected = 0
        decode_ns = 0
        code = "CONNECT_FAILED"
        activity = heartbeat = time.monotonic()
        with self._condition:
            base_sequence = source.stats.decoded_frames
            source.process = process
        try:
            process.start()
            child.close()
            while not source.stopped.is_set():
                if parent.poll(0.02):
                    message = parent.recv()
                    if message[0] == "opening":
                        opening = True
                        activity = time.monotonic()
                    elif message[0] == "opened":
                        opening = True
                        opened = True
                        activity = time.monotonic()
                        code = "READ_TIMEOUT"
                    elif message[0] == "format":
                        if memory is not None:
                            memory.close()
                            memory.unlink()
                            memory = None
                        memory = shared_memory.SharedMemory(create=True, size=message[1] * message[2] * 3)
                        memory_shape = (message[2], message[1], 3)
                        parent.send(memory.name)
                    elif message[0] == "error":
                        code = message[1]
                        break
                if guard.acquire(timeout=0.01):
                    try:
                        current_decoded, current_selected = metadata[DECODED], metadata[SELECTED]
                        current_decode_ns = metadata[DECODE_NS]
                        pending = None
                        if (current_selected > selected and memory is not None
                                and (metadata[HEIGHT], metadata[WIDTH], 3) == memory_shape):
                            image = np.ndarray((metadata[HEIGHT], metadata[WIDTH], 3),
                                               dtype=np.uint8, buffer=memory.buf).copy()
                            pending = _Frame(
                                image, base_sequence + metadata[SEQUENCE], metadata[RECEIVED],
                                metadata[UTC_NS], None if metadata[MEDIA_MS] < 0 else metadata[MEDIA_MS],
                                metadata[FRAME_DECODE_NS],
                            )
                    finally:
                        guard.release()
                    with self._condition:
                        self._count(source, decoded_frames=current_decoded - decoded,
                                    selected_frames=current_selected - selected,
                                    decode_time_ms=(current_decode_ns - decode_ns) / 1e6)
                        if pending is None:
                            self._count(source, dropped_frames=current_selected - selected)
                        if pending is not None:
                            if source.stopped.is_set():
                                self._count(source, dropped_frames=current_selected - selected)
                            else:
                                self._drop_slot(source)
                                self._count(source, dropped_frames=current_selected - selected - 1)
                                source.slot = pending
                                if source.state != SourceState.RUNNING:
                                    self._state(source, SourceState.RUNNING)
                                self._condition.notify_all()
                    if current_decoded > decoded:
                        activity = time.monotonic()
                    decoded, selected = current_decoded, current_selected
                    decode_ns = current_decode_ns
                now = time.monotonic()
                if now - heartbeat >= 1:
                    with self._condition:
                        self._send(source, StreamStateEvent, state=source.state)
                    heartbeat = now
                if opened:
                    phase, timeout = "read", source.config.read_timeout_s
                elif opening:
                    phase, timeout = "open", source.config.connect_timeout_s
                else:
                    phase, timeout = "spawn", source.config.decoder_start_timeout_s
                if now - activity > timeout:
                    logger.warning("Источник %s: таймаут декодера, фаза=%s, лимит=%.2f с",
                                   source.config.source_id, phase, timeout)
                    break
                if not process.is_alive():
                    break
        except (EOFError, OSError):
            pass
        finally:
            stopped.set()
            # Декодер изолирован: зависший open/read/release можно завершить.
            if process.pid is not None:
                process.join(0.1)
                if process.is_alive():
                    process.terminate()
                    process.join(0.3)
                if process.is_alive():
                    process.kill()
                    process.join(0.5)
                if process.is_alive():
                    raise TimeoutError("Декодер не завершён.")
            # Последний снимок мог остаться между сообщением об ошибке и завершением.
            # Lock после принудительного завершения может остаться занят навсегда.
            if guard.acquire(timeout=0.01):
                try:
                    with self._condition:
                        self._count(source, decoded_frames=metadata[DECODED] - decoded,
                                    selected_frames=metadata[SELECTED] - selected,
                                    decode_time_ms=(metadata[DECODE_NS] - decode_ns) / 1e6,
                                    dropped_frames=metadata[SELECTED] - selected)
                finally:
                    guard.release()
            parent.close()
            child.close()
            if memory is not None:
                memory.close()
                memory.unlink()
        return code, decoded > 0

    def _release_work(self, work: _Work) -> None:
        with self._condition:
            work.source.busy = False
            self._condition.notify_all()

    def _discard_work(self, work: _Work) -> None:
        with self._condition:
            self._count(work.source, dropped_frames=1)
        self._release_work(work)

    def _fail_work(self, work: _Work) -> None:
        with self._condition:
            source = work.source
            self._count(source, dropped_frames=1)
            if not source.stopped.is_set():
                source.failure = "INFERENCE_FAILED"
                source.stopped.set()
            self._drop_slot(source)
        self._release_work(work)

    def _predict_crops(self, crops):
        requested = time.monotonic_ns()
        predictions = []
        wait_ms = inference_ms = 0.0
        for offset in range(0, len(crops), MAX_INFERENCE_FACES):
            chunk = crops[offset:offset + MAX_INFERENCE_FACES]
            if isinstance(self.predict, SerializedPredict):
                result, waiting, running = self.predict.measure(chunk)
            else:
                started = time.monotonic_ns()
                result = self.predict(chunk)
                waiting, running = 0.0, (time.monotonic_ns() - started) / 1e6
            if len(result) != len(chunk):
                raise ValueError("Classifier returned an unexpected number of predictions.")
            predictions.extend(result)
            wait_ms += waiting
            inference_ms += running
        completed = time.monotonic_ns()
        if len(predictions) != len(crops):
            raise ValueError("Classifier returned an unexpected number of predictions.")
        return predictions, wait_ms, inference_ms, requested, completed

    def _publish_work(self, work, predictions, wait_ms, inference_ms,
                      requested, prediction_completed, batch_faces):
        source, frame = work.source, work.frame
        preview_started = time.monotonic_ns()
        faces = [
            FaceResult(bbox=box, emotion=p["emotion"], confidence=p["confidence"])
            for (box, _), p in zip(work.detected, predictions, strict=True)
        ]
        draw_faces(frame.image, faces)
        height, width = frame.image.shape[:2]
        scale = min(1.0, 640 / max(width, height))
        preview = cv2.resize(frame.image, (max(1, round(width * scale)), max(1, round(height * scale))))
        ok, jpeg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("Не удалось сформировать JPEG.")
        completed_ns = time.monotonic_ns()
        with self._condition:
            if source.stopped.is_set():
                self._count(source, dropped_frames=1)
                return
            event = StreamFrameEvent(
                source_id=source.config.source_id, run_id=source.config.run_id,
                sequence=frame.sequence,
                timestamp_ms=max(0, (frame.received_ns - source.started_ns) // 1_000_000),
                media_timestamp_ms=frame.media_ms,
                captured_at=datetime.fromtimestamp(frame.utc_ns / 1e9, tz=timezone.utc),
                received_monotonic_ns=frame.received_ns, completed_monotonic_ns=completed_ns,
                width=width, height=height, faces=faces, preview_jpeg=jpeg.tobytes(),
                timings=FrameTimings(
                    decode_ms=frame.decode_ns / 1e6,
                    queue_wait_ms=max(0, work.detection_started - frame.received_ns) / 1e6,
                    detection_ms=(work.detection_completed - work.detection_started) / 1e6,
                    predict_wait_ms=wait_ms, inference_ms=inference_ms,
                    preview_ms=(completed_ns - preview_started) / 1e6,
                    batch_wait_ms=(max(0, requested - work.detection_completed)
                                   + max(0, preview_started - prediction_completed)
                                   + max(0, prediction_completed - requested
                                         - round((wait_ms + inference_ms) * 1e6))) / 1e6,
                    inference_batch_size=batch_faces,
                ),
                stats=source.stats.model_copy(update={"processed_frames": source.stats.processed_frames + 1}),
            )
            source.stats = event.stats
            source.emit(event)

    def _process_group(self, group):
        active = []
        for work in group:
            if work.source.stopped.is_set():
                self._discard_work(work)
            else:
                active.append(work)
        if not active:
            return
        crops = [crop for work in active for _, crop in work.detected]
        try:
            predictions, wait_ms, inference_ms, requested, completed = self._predict_crops(crops)
        except Exception:
            # Ошибка одного набора лиц не должна завершить другие источники пакета.
            # Повтор по источникам нужен только в ошибочном пути.
            for work in active:
                if work.source.stopped.is_set():
                    self._discard_work(work)
                    continue
                if len(active) == 1:
                    self._fail_work(work)
                    continue
                try:
                    own = [crop for _, crop in work.detected]
                    result, wait_ms, inference_ms, requested, completed = self._predict_crops(own)
                    self._publish_work(work, result, wait_ms, inference_ms, requested, completed,
                                       min(len(own), MAX_INFERENCE_FACES))
                except Exception:
                    self._fail_work(work)
                else:
                    self._release_work(work)
            return
        offset = 0
        for work in active:
            count = len(work.detected)
            try:
                self._publish_work(work, predictions[offset:offset + count], wait_ms, inference_ms,
                                   requested, completed, min(len(crops), MAX_INFERENCE_FACES))
            except Exception:
                self._fail_work(work)
            else:
                self._release_work(work)
            offset += count

    def _process_frames(self) -> None:
        detector = None
        while True:
            with self._condition:
                ready = []
                for _ in range(len(self._rotation)):
                    source_id = self._rotation[0]
                    self._rotation.rotate(-1)
                    source = self._sources[source_id]
                    if source.slot is not None and not source.stopped.is_set():
                        frame, source.slot = source.slot, None
                        source.busy = True
                        ready.append(_Work(source, frame))
                        if len(ready) >= self.batch_size:
                            break
                if not ready:
                    if self._closed:
                        return
                    self._condition.wait(timeout=0.1)
                    continue
            group = []
            for work in ready:
                if work.source.stopped.is_set():
                    self._discard_work(work)
                    continue
                try:
                    work.detection_started = time.monotonic_ns()
                    if detector is None:
                        detector = FaceDetector(max_side=self.detector_max_side)
                    work.detected = detector.detect(work.frame.image)
                    work.detection_completed = time.monotonic_ns()
                    if work.detected:
                        group.append(work)
                    else:
                        self._publish_work(work, [], 0.0, 0.0,
                                           work.detection_completed, work.detection_completed, 0)
                        self._release_work(work)
                except Exception:
                    self._fail_work(work)
            self._process_group(group)
