from pathlib import Path

import cv2
import numpy as np
import pytest

from app.video import FaceDetector, sample_frames
from scripts.evaluate import match_faces

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('bad', ['nan', 'inf', '-inf', '0', '-0.1', '1.01', 'invalid'])
def test_invalid_detector_threshold_fails_before_loading_model(monkeypatch, bad):
    monkeypatch.setenv('EMOTION_DETECTOR_SCORE_THRESHOLD', bad)
    monkeypatch.setattr(cv2.FaceDetectorYN, 'create', lambda *args: pytest.fail('Model must not load'))
    with pytest.raises(ValueError, match='score_threshold'):
        FaceDetector()


def test_explicit_detector_threshold_overrides_environment(monkeypatch):
    monkeypatch.setenv('EMOTION_DETECTOR_SCORE_THRESHOLD', 'invalid')
    calls = []
    monkeypatch.setattr(cv2.FaceDetectorYN, 'create', lambda *args: calls.append(args[3]))
    detector = FaceDetector(score_threshold=.8)
    assert detector.score_threshold == .8 and calls == [.8]


def test_default_detector_threshold_preserves_previous_mode(monkeypatch):
    monkeypatch.delenv('EMOTION_DETECTOR_SCORE_THRESHOLD', raising=False)
    calls = []
    monkeypatch.setattr(cv2.FaceDetectorYN, 'create', lambda *args: calls.append(args[3]))
    assert FaceDetector().score_threshold == .9
    assert calls == [.9]


@pytest.mark.parametrize('side', [0, 640])
def test_relaxed_threshold_recovers_visible_profile_and_keeps_original_crops(side):
    video = ROOT / 'testdata/raw/mixkit/mixkit_happy_couple_008.mp4'
    _, image = next(sample_frames(video, 2))
    # Face regions checked visually on this exact first frame; not classifier labels.
    regions = [dict(bbox=[570, 150, 700, 360]), dict(bbox=[750, 280, 900, 450])]
    before = FaceDetector(side, score_threshold=.9).detect(image)
    after = FaceDetector(side, score_threshold=.8).detect(image)
    before_pairs, _, _ = match_faces([dict(bbox=b) for b, _ in before], regions)
    after_pairs, _, _ = match_faces([dict(bbox=b) for b, _ in after], regions)
    assert len(before_pairs) == 1
    assert len(after_pairs) == 2
    for (x1, y1, x2, y2), crop in after:
        np.testing.assert_array_equal(crop, image[y1:y2, x1:x2])
        assert not np.shares_memory(crop, image)


@pytest.mark.parametrize('side', [0, 640])
def test_relaxed_threshold_has_no_detections_on_negative_control_clips(side):
    detector = FaceDetector(side, score_threshold=.8)
    for name in ['mixkit_no_people_015.mp4', 'mixkit_no_people_016.mp4']:
        for _, image in sample_frames(ROOT / 'testdata/raw/mixkit' / name, 2):
            assert detector.detect(image) == []
