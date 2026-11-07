import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol
from uuid import UUID

import cv2
import imageio_ffmpeg

from app.schemas import AnalysisResult, FrameResult, VideoInfo


class Analyzer(Protocol):
    """Граница интеграции: синхронный анализ выполняется в рабочем потоке.

    Реализация записывает output_path (MP4/H.264), возвращает результат и вызывает
    progress(processed_frames) по мере работы. Модель загружается в экземпляре один раз.
    """

    def analyze(
        self, source: Path, output_path: Path, job_id: UUID,
        video: VideoInfo, analysis_fps: int, progress: Callable[[int], None],
    ) -> AnalysisResult: ...


class StubAnalyzer:
    """Проверка API без детектора и ML. Не создает предсказания эмоций."""

    def analyze(
        self, source: Path, output_path: Path, job_id: UUID,
        video: VideoInfo, analysis_fps: int, progress: Callable[[int], None],
    ) -> AnalysisResult:
        capture = cv2.VideoCapture(str(source))
        encoder = None
        frames: list[FrameResult] = []
        output_width = video.width + video.width % 2
        output_height = video.height + video.height % 2
        args = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{output_width}x{output_height}",
            "-r", str(analysis_fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path),
        ]
        try:
            if not capture.isOpened():
                raise RuntimeError("Не удалось открыть видео для обработки.")
            with tempfile.TemporaryFile() as errors:
                encoder = subprocess.Popen(
                    args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                index = 0
                target_ms = 0.0
                source_fps = capture.get(cv2.CAP_PROP_FPS)
                expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    timestamp = capture.get(cv2.CAP_PROP_POS_MSEC)
                    if timestamp <= 0 and index:
                        timestamp = index * 1000 / source_fps
                    index += 1
                    if timestamp + 0.01 < target_ms:
                        continue
                    frames.append(FrameResult(timestamp_ms=round(timestamp)))
                    target_ms = len(frames) * 1000 / analysis_fps
                    # Пометка видна и в видео, и в JSON: результат не имитирует ML.
                    cv2.putText(frame, "STUB: ML not connected", (8, min(30, video.height - 2)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    frame = cv2.copyMakeBorder(frame, 0, video.height % 2, 0, video.width % 2,
                                               cv2.BORDER_CONSTANT)
                    encoder.stdin.write(frame.tobytes())
                    progress(len(frames))
                if index < expected_frames:
                    raise RuntimeError("Видеодорожка оборвалась до последнего кадра.")
                encoder.stdin.close()
                return_code = encoder.wait(timeout=30)
                if return_code or not frames:
                    errors.seek(0)
                    detail = errors.read(2000).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Не удалось сформировать видео: {detail}")
            return AnalysisResult(job_id=job_id, analysis_mode="stub", video=video,
                                  analysis_fps=analysis_fps, frames=frames)
        finally:
            capture.release()
            if encoder is not None:
                if encoder.poll() is None:
                    encoder.kill()
                    encoder.wait()
                if encoder.stdin and not encoder.stdin.closed:
                    encoder.stdin.close()
