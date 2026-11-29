"""Изолированный декодер. Межпроцессный слот содержит только последний выбранный кадр."""

import math
import os
import time
from multiprocessing import shared_memory

import cv2
import numpy as np

# Индексы общей метаинформации под одним multiprocessing.Lock.
DECODED, SELECTED, WIDTH, HEIGHT, RECEIVED, UTC_NS, MEDIA_MS, SEQUENCE = range(8)
DECODE_NS, FRAME_DECODE_NS = 8, 9


def capture_source(config, control, metadata, guard, stopped):
    # OpenCV/FFmpeg могут печатать URL с паролем в native stderr.
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    capture = None
    memory = None
    try:
        # Импорты и spawn завершены. Только теперь начинается открытие источника.
        control.send(("opening",))
        capture = cv2.VideoCapture(
            config.uri, cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, max(1, round(config.connect_timeout_s * 1000)),
             cv2.CAP_PROP_READ_TIMEOUT_MSEC, max(1, round(config.read_timeout_s * 1000)),
             cv2.CAP_PROP_N_THREADS, 1],
        )
        if not capture.isOpened():
            control.send(("error", "CONNECT_FAILED"))
            return
        control.send(("opened",))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if config.kind == "video" and (not math.isfinite(fps) or fps <= 0):
            control.send(("error", "DECODE_FAILED"))
            return
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        cycle_frames = 0
        cycle_start = time.monotonic()
        previous_media = -1.0
        session_start = cycle_start
        target_index = 0
        shape = None

        while not stopped.is_set():
            read_started = time.monotonic_ns()
            ok, frame = capture.read()
            decode_ns = time.monotonic_ns() - read_started
            with guard:
                metadata[DECODE_NS] += decode_ns
            if not ok or frame is None:
                if config.kind == "rtsp":
                    control.send(("error", "READ_TIMEOUT"))
                    return
                if cycle_frames == 0 or (math.isfinite(count) and cycle_frames < count):
                    control.send(("error", "DECODE_FAILED"))
                    return
                # Следующий цикл начинается после полной длительности последнего кадра.
                cycle_start += max(cycle_frames / fps, (previous_media + 1000 / fps) / 1000)
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    control.send(("error", "DECODE_FAILED"))
                    return
                cycle_frames = 0
                previous_media = -1.0
                continue

            media_ms = None
            if config.kind == "video":
                media_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if not math.isfinite(media_ms) or media_ms < 0 or media_ms <= previous_media:
                    media_ms = cycle_frames * 1000 / fps
                previous_media = media_ms
                if stopped.wait(max(0.0, cycle_start + media_ms / 1000 - time.monotonic())):
                    return
            cycle_frames += 1
            received_ns = time.monotonic_ns()
            utc_ns = time.time_ns()
            selection_time = received_ns / 1e9
            if media_ms is not None:
                selection_time = cycle_start + media_ms / 1000
            reached_index = math.floor((selection_time - session_start + 1e-6) * config.analysis_fps)
            selected = reached_index >= target_index
            if selected:
                target_index = reached_index + 1
                if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                    control.send(("error", "DECODE_FAILED"))
                    return
                if frame.shape != shape:
                    if memory is not None:
                        memory.close()
                    control.send(("format", frame.shape[1], frame.shape[0]))
                    # Родитель ограничивает время ожидания и завершает зависший процесс.
                    memory = shared_memory.SharedMemory(name=control.recv(), track=False)
                    shape = frame.shape
                with guard:
                    np.ndarray(shape, dtype=np.uint8, buffer=memory.buf)[:] = frame
                    metadata[SELECTED] += 1
                    metadata[WIDTH], metadata[HEIGHT] = shape[1], shape[0]
                    metadata[RECEIVED], metadata[UTC_NS] = received_ns, utc_ns
                    metadata[MEDIA_MS] = -1 if media_ms is None else round(media_ms)
                    metadata[SEQUENCE] = metadata[DECODED]
                    metadata[FRAME_DECODE_NS] = decode_ns
                    metadata[DECODED] += 1
            else:
                with guard:
                    metadata[DECODED] += 1
    except Exception:
        # Текст исключения декодера также может содержать адрес/пароль.
        try:
            control.send(("error", "DECODE_FAILED"))
        except (OSError, EOFError):
            pass
    finally:
        if capture is not None:
            capture.release()
        if memory is not None:
            memory.close()
        control.close()
