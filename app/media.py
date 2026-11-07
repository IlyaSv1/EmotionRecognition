import math
from pathlib import Path

import cv2

from app.config import Settings
from app.schemas import VideoInfo


class MediaError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def inspect_video(path: Path, settings: Settings) -> VideoInfo:
    """Проверить контейнер, кодек, метаданные и читаемость первого кадра."""
    with path.open("rb") as source:
        header = source.read(32)
    if len(header) < 12 or header[4:8] != b"ftyp" or header[8:12] == b"qt  ":
        raise MediaError(415, "UNSUPPORTED_FORMAT", "Ожидается видео MP4 с кодеком H.264.")

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise MediaError(422, "UNREADABLE_VIDEO", "Не удалось открыть видеодорожку.")
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4)).lower()
        if codec not in {"avc1", "h264", "x264"}:
            raise MediaError(415, "UNSUPPORTED_CODEC", "Поддерживается только кодек H.264.")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or not 2 <= fps <= 30:
            raise MediaError(422, "INVALID_FPS", "Частота видео должна быть от 2 до 30 кадров/с.")
        if not math.isfinite(count) or count <= 0:
            raise MediaError(422, "INVALID_DURATION", "Не удалось определить длительность видео.")
        duration = count / fps
        if duration > settings.max_duration_seconds:
            raise MediaError(422, "VIDEO_TOO_LONG", "Длительность видео не должна превышать 60 секунд.")
        short, long = sorted((width, height))
        if short <= 0 or long > 1920 or short > 1080:
            raise MediaError(422, "INVALID_RESOLUTION", "Максимальное разрешение — 1920×1080, включая портретное видео.")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise MediaError(422, "UNREADABLE_VIDEO", "Не удалось прочитать первый кадр видео.")
        return VideoInfo(width=width, height=height, duration_ms=round(duration * 1000))
    finally:
        capture.release()
