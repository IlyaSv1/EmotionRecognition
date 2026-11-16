from uuid import uuid4

import cv2
import numpy as np
import pytest

from app.analysis import VideoAnalyzer
from app.config import Settings
from app.media import inspect_video
from app.schemas import VideoInfo
from app.video import FaceDetector, mp4_writer, sample_frames


def test_video_analyzer_samples_frames_and_skips_predictor_without_faces(tmp_path, video_factory):
    source = tmp_path / "source.mp4"
    source.write_bytes(video_factory(fps=7, duration=1.2, size="120x160"))
    output = tmp_path / "result.mp4"
    video = inspect_video(source, Settings())

    def predict(_):
        pytest.fail("Классификатор вызван на кадре без лиц.")

    progress = []
    result = VideoAnalyzer(predict).analyze(source, output, uuid4(), video, 2, progress.append)

    assert result.analysis_mode == "model"
    assert [frame.timestamp_ms for frame in result.frames] == [0, 571, 1000]
    assert all(frame.faces == [] for frame in result.frames)
    assert progress == [1, 2, 3]
    output_info = inspect_video(output, Settings())
    assert (output_info.width, output_info.height, output_info.duration_ms) == (120, 160, 1500)


def test_detector_clips_and_preserves_bgr_crops(monkeypatch):
    class TestModel:
        def setInputSize(self, size):
            assert size == (80, 60)

        def detect(self, frame):
            return 1, np.array([
                [-2, 4, 12, 12], [72, 50, 15, 20], [80, 0, 10, 10],
            ], dtype=np.float32)

    monkeypatch.setattr(cv2.FaceDetectorYN, "create", lambda *args: TestModel())
    frame = np.full((60, 80, 3), (13, 27, 58), dtype=np.uint8)

    detected = FaceDetector().detect(frame)

    assert [box for box, _ in detected] == [(0, 4, 10, 16), (72, 50, 80, 60)]
    for (x1, y1, x2, y2), crop in detected:
        np.testing.assert_array_equal(crop, frame[y1:y2, x1:x2])


def test_video_analyzer_keeps_predictions_in_face_order(tmp_path, valid_video, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(valid_video)
    output = tmp_path / "result.mp4"
    boxes = [(0, 0, 20, 20), (40, 40, 70, 60)]

    def detect(_, frame):
        return [((x1, y1, x2, y2), frame[y1:y2, x1:x2].copy())
                for x1, y1, x2, y2 in boxes]

    def predict(crops):
        assert [crop.shape for crop in crops] == [(20, 20, 3), (20, 30, 3)]
        return [{"emotion": "happy", "confidence": 0.9}, {"emotion": "sad", "confidence": 0.8}]

    monkeypatch.setattr(FaceDetector, "detect", detect)
    result = VideoAnalyzer(predict).analyze(
        source, output, uuid4(), inspect_video(source, Settings()), 2, lambda _: None,
    )

    assert all([face.bbox for face in frame.faces] == boxes for frame in result.frames)
    assert all([face.emotion for face in frame.faces] == ["happy", "sad"] for frame in result.frames)


def test_unreadable_video_does_not_publish_output(tmp_path):
    source = tmp_path / "broken.mp4"
    source.write_bytes(b"invalid video")
    output = tmp_path / "result.mp4"

    with pytest.raises(RuntimeError, match="открыть видео"):
        VideoAnalyzer(lambda _: []).analyze(
            source, output, uuid4(), VideoInfo(width=160, height=120, duration_ms=1000), 2,
            lambda _: None,
        )

    assert not output.exists()


def test_rejects_video_below_analysis_rate(tmp_path, video_factory):
    source = tmp_path / "slow.mp4"
    source.write_bytes(video_factory(fps=1, duration=2))

    with pytest.raises(RuntimeError, match="Частота видео ниже"):
        list(sample_frames(source, 2))


def test_partial_decode_does_not_publish_output(tmp_path, monkeypatch):
    class InterruptedCapture:
        released = False
        frames = iter([(True, np.zeros((120, 160, 3), dtype=np.uint8)), (False, None)])

        def isOpened(self):
            return True

        def get(self, property_id):
            return {
                cv2.CAP_PROP_FPS: 2.0,
                cv2.CAP_PROP_FRAME_COUNT: 2.0,
                cv2.CAP_PROP_POS_MSEC: 0.0,
            }[property_id]

        def read(self):
            return next(self.frames)

        def release(self):
            self.released = True

    capture = InterruptedCapture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    output = tmp_path / "result.mp4"
    progress = []

    with pytest.raises(RuntimeError, match="Видеодорожка оборвалась"):
        VideoAnalyzer(lambda _: []).analyze(
            tmp_path / "source.mp4", output, uuid4(),
            VideoInfo(width=160, height=120, duration_ms=1000), 2, progress.append,
        )

    assert progress == [1]
    assert capture.released
    assert not output.exists()


def test_writer_pads_odd_dimensions(tmp_path):
    output = tmp_path / "padded.mp4"
    video = VideoInfo(width=159, height=119, duration_ms=500)
    with mp4_writer(output, video, 2) as write:
        write(np.zeros((119, 159, 3), dtype=np.uint8))

    info = inspect_video(output, Settings())
    assert (info.width, info.height, info.duration_ms) == (160, 120, 500)
