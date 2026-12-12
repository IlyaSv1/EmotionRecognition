"""Декодирование, детекция лиц и кодирование размеченных кадров."""

import math
import os
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from numpy.typing import NDArray

from app.schemas import FaceResult, VideoInfo

Frame = NDArray[np.uint8]
Box = tuple[int, int, int, int]


def sample_frames(source: Path, analysis_fps: int) -> Iterator[tuple[int, Frame]]:
    """Выбрать первый доступный кадр на каждой отметке частоты анализа."""
    if analysis_fps <= 0:
        raise ValueError("Частота анализа должна быть положительной.")
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise RuntimeError("Не удалось открыть видео для обработки.")
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(source_fps) or source_fps < analysis_fps:
            raise RuntimeError("Частота видео ниже частоты анализа или неизвестна.")

        expected_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        decoded = 0
        origin_ms = 0.0
        previous_ms = 0.0
        target_index = 0
        interval_ms = 1000 / analysis_fps
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            raw_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            if decoded == 0 and math.isfinite(raw_ms) and raw_ms >= 0:
                origin_ms = raw_ms
            timestamp_ms = raw_ms - origin_ms
            if not math.isfinite(timestamp_ms) or timestamp_ms < previous_ms or (
                decoded > 0 and timestamp_ms == 0
            ):
                timestamp_ms = max(previous_ms, decoded * 1000 / source_fps)
            previous_ms = timestamp_ms
            decoded += 1

            # Допуск только для погрешности вычислений на границе отметки.
            reached_index = math.floor((timestamp_ms + 1e-6) / interval_ms)
            if reached_index >= target_index:
                target_index = reached_index + 1
                yield round(timestamp_ms), frame

        if decoded == 0:
            raise RuntimeError("В видео нет читаемых кадров.")
        if math.isfinite(expected_frames) and decoded < expected_frames:
            raise RuntimeError("Видеодорожка оборвалась до последнего кадра.")
    finally:
        capture.release()


class FaceDetector:
    def __init__(self, max_side: int = 0, score_threshold: float | None = None) -> None:
        if not isinstance(max_side, int) or max_side < 0:
            raise ValueError("max_side must be a non-negative integer.")
        value = os.environ.get("EMOTION_DETECTOR_SCORE_THRESHOLD", "0.9") if score_threshold is None else score_threshold
        try:
            threshold = float(value)
        except (TypeError, ValueError):
            raise ValueError("score_threshold must be finite and in (0, 1].") from None
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("score_threshold must be finite and in (0, 1].")
        self.max_side = max_side
        self.score_threshold = threshold
        model_path = Path(__file__).with_name("models") / "face_detection_yunet_2023mar.onnx"
        self.model = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), threshold)

    def detect(self, frame: Frame) -> list[tuple[Box, Frame]]:
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_side / max(width, height)) if self.max_side else 1.0
        image = frame
        if scale < 1:
            image = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        self.model.setInputSize((image.shape[1], image.shape[0]))
        _, detections = self.model.detect(image)
        if detections is None:
            return []
        faces = []
        for detection in detections:
            x, y, w, h = detection[:4]
            sx, sy = width / image.shape[1], height / image.shape[0]
            x, y, w, h = x * sx, y * sy, w * sx, h * sy
            x1, y1 = max(0, math.floor(x)), max(0, math.floor(y))
            x2, y2 = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
            if x1 < x2 and y1 < y2:
                faces.append(((x1, y1, x2, y2), frame[y1:y2, x1:x2].copy()))
        return faces


def draw_faces(frame: Frame, faces: list[FaceResult]) -> None:
    for face in faces:
        x1, y1, x2, y2 = face.bbox
        color = (80, 220, 80)
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        label = f"{face.emotion} {face.confidence:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
        text_x = max(0, min(x1, frame.shape[1] - text_width - 1))
        text_y = y1 - baseline - 2
        if text_y < text_height:
            text_y = min(frame.shape[0] - 1, y1 + text_height + 2)
        cv2.putText(frame, label, (text_x, text_y), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, (text_x, text_y), font, scale, color, 1, cv2.LINE_AA)


@contextmanager
def mp4_writer(
    output_path: Path, video: VideoInfo, analysis_fps: int,
) -> Iterator[Callable[[Frame], None]]:
    """Записать MP4/H.264 без звука, опубликовав файл после завершения FFmpeg."""
    pad_right, pad_bottom = video.width % 2, video.height % 2
    size = f"{video.width + pad_right}x{video.height + pad_bottom}"
    with tempfile.TemporaryDirectory(dir=output_path.parent) as directory:
        temporary_path = Path(directory) / "video.mp4"
        args = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size,
            "-r", str(analysis_fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(temporary_path),
        ]
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            ) as encoder:
                assert encoder.stdin is not None

                def write(frame: Frame) -> None:
                    if frame.shape != (video.height, video.width, 3) or frame.dtype != np.uint8:
                        raise RuntimeError("Размер или формат кадра не соответствует параметрам видео.")
                    if pad_right or pad_bottom:
                        frame = cv2.copyMakeBorder(
                            frame, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT,
                        )
                    encoder.stdin.write(frame.tobytes())

                try:
                    yield write
                    encoder.stdin.close()
                    if encoder.wait(timeout=30) != 0:
                        errors.seek(0)
                        detail = errors.read(2000).decode("utf-8", errors="replace").strip()
                        raise RuntimeError(f"Не удалось сформировать видео: {detail}")
                except BrokenPipeError as error:
                    errors.seek(0)
                    detail = errors.read(2000).decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"FFmpeg прервал запись видео: {detail}") from error
                finally:
                    if encoder.poll() is None:
                        encoder.kill()
                        encoder.wait()
        temporary_path.replace(output_path)
