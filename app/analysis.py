from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Protocol
from uuid import UUID

import cv2

from app.schemas import AnalysisResult, FaceResult, FrameResult, VideoInfo
from app.video import FaceDetector, Frame, draw_faces, mp4_writer, sample_frames


class Analyzer(Protocol):
    """Граница интеграции: синхронный анализ выполняется в рабочем потоке.

    Реализация записывает output_path (MP4/H.264), возвращает результат и вызывает
    progress(processed_frames) по мере работы. Модель загружается в экземпляре один раз.
    """

    def analyze(
        self, source: Path, output_path: Path, job_id: UUID,
        video: VideoInfo, analysis_fps: int, progress: Callable[[int], None],
    ) -> AnalysisResult: ...


class VideoAnalyzer:
    """Анализ видео с детектором OpenCV и подключаемым классификатором эмоций."""

    def __init__(self, predict: Callable[[list[Frame]], list[dict]]) -> None:
        self.predict = predict
        self.detector = FaceDetector()

    def analyze(
        self, source: Path, output_path: Path, job_id: UUID,
        video: VideoInfo, analysis_fps: int, progress: Callable[[int], None],
    ) -> AnalysisResult:
        frames: list[FrameResult] = []
        with closing(sample_frames(source, analysis_fps)) as sampled:
            with mp4_writer(output_path, video, analysis_fps) as write:
                for timestamp_ms, frame in sampled:
                    detected = self.detector.detect(frame)
                    predictions = self.predict([crop for _, crop in detected]) if detected else []
                    faces = [
                        FaceResult(bbox=bbox, emotion=prediction["emotion"],
                                   confidence=prediction["confidence"])
                        for (bbox, _), prediction in zip(detected, predictions, strict=True)
                    ]
                    draw_faces(frame, faces)
                    write(frame)
                    frames.append(FrameResult(timestamp_ms=timestamp_ms, faces=faces))
                    progress(len(frames))
        return AnalysisResult(job_id=job_id, analysis_mode="model", video=video,
                              analysis_fps=analysis_fps, frames=frames)


class StubAnalyzer:
    """Проверка API без детектора и ML. Не создает предсказания эмоций."""

    def analyze(
        self, source: Path, output_path: Path, job_id: UUID,
        video: VideoInfo, analysis_fps: int, progress: Callable[[int], None],
    ) -> AnalysisResult:
        frames: list[FrameResult] = []
        with closing(sample_frames(source, analysis_fps)) as sampled:
            with mp4_writer(output_path, video, analysis_fps) as write:
                for timestamp_ms, frame in sampled:
                    cv2.putText(frame, "STUB: ML not connected", (8, min(30, video.height - 2)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    write(frame)
                    frames.append(FrameResult(timestamp_ms=timestamp_ms))
                    progress(len(frames))
        return AnalysisResult(job_id=job_id, analysis_mode="stub", video=video,
                              analysis_fps=analysis_fps, frames=frames)
