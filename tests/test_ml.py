
import numpy as np
import pytest

from app import ml


def test_empty_faces(monkeypatch):
    """An empty batch must not load the model."""

    def unexpected_load():
        raise AssertionError("Model must not be loaded")

    monkeypatch.setattr(ml, "_get_model", unexpected_load)

    assert ml.predict([]) == []


@pytest.mark.parametrize("face", [
    np.zeros((0, 10, 3), dtype=np.uint8),
    np.zeros((10, 10), dtype=np.uint8),
    np.zeros((10, 10, 3), dtype=np.float32),
    np.zeros((10, 10, 4), dtype=np.uint8),
])
def test_invalid_face(face):
    """Invalid input images must be rejected."""

    with pytest.raises(ValueError):
        ml.predict([face])


def test_multiple_faces(monkeypatch):
    """Predictions must preserve order and convert BGR to RGB."""

    calls = []

    class FakeModel:
        def predict_emotions(self, images, logits=False):
            assert logits is False
            assert len(images) == 2

            np.testing.assert_array_equal(
                images[0][0, 0], [30, 20, 10]
            )
            np.testing.assert_array_equal(
                images[1][0, 0], [7, 5, 3]
            )

            calls.append(1)

            return (
                ["Anger", "Happiness"],
                np.array([
                    [0.2, 0.7, 0.1],
                    [0.1, 0.3, 0.6],
                ]),
            )

    monkeypatch.setattr(ml, "_get_model", lambda: FakeModel())

    face1 = np.full((10, 10, 3), (10, 20, 30), dtype=np.uint8)
    face2 = np.full((10, 10, 3), (3, 5, 7), dtype=np.uint8)

    results = ml.predict([face1, face2])

    assert len(results) == 2
    assert results[0]["emotion"] == "angry"
    assert results[1]["emotion"] == "happy"
    assert results[0]["confidence"] == pytest.approx(0.7)
    assert results[1]["confidence"] == pytest.approx(0.6)
    assert calls == [1]


def test_model_loaded_once(monkeypatch):
    """The model must be initialized only once."""

    ml._get_model.cache_clear()
    instances = []

    class FakeRecognizer:
        def __init__(self, engine, model_name, device):
            instances.append(self)

    monkeypatch.setattr(
        ml, "EmotiEffLibRecognizer", FakeRecognizer
    )

    try:
        first = ml._get_model()
        second = ml._get_model()

        assert first is second
        assert len(instances) == 1
    finally:
        ml._get_model.cache_clear()
