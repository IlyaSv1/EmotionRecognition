"""Contract and fail-closed tests; no real model files or network needed."""
import hashlib

import numpy as np
import pytest
import torch

from app import ml


class FakeBackbone(torch.nn.Module):
    def forward(self, x):
        f = torch.zeros((len(x), 1408), dtype=torch.float32)
        f[:, 0] = x[:, 0, 0, 0]
        return f


class FakeRecognizer:
    def __init__(self):
        self.model = FakeBackbone()
        self.idx_to_emotion_class = dict(enumerate(ml.EMOTION_MAP))
        self.calls = []

    def _preprocess(self, face):
        self.calls.append(face[0, 0].tolist())
        x = torch.zeros((3, 260, 260), dtype=torch.float32)
        x[0, 0, 0] = float(face[0, 0, 0])
        return x


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    clear = ml._get_v33.cache_clear
    clear()
    monkeypatch.delenv(ml.V33_WEIGHTS_ENV, raising=False)
    monkeypatch.delenv(ml.V35_MODE_ENV, raising=False)
    path = tmp_path / "head.npz"
    model = FakeRecognizer()
    weights = np.zeros((7, 1408), dtype=np.float32)
    weights[0, 0] = 0.1
    bias = np.zeros(7, dtype=np.float32)
    bias[4] = 2.0

    def save(classes=ml.V33_CLASSES, w=weights, b=bias):
        np.savez(path, classes=np.array(classes), weights=w, bias=b)
        monkeypatch.setattr(ml, "V33_HEAD_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())

    save()
    monkeypatch.setenv(ml.V33_WEIGHTS_ENV, str(path))
    monkeypatch.setattr(ml, "V33_BACKBONE_SHA256", ml._backbone_fingerprint(model.model))
    monkeypatch.setattr(ml, "_get_model", lambda: model)
    yield path, model, save
    clear()


def face(red=30):
    return np.full((8, 8, 3), (10, 20, red), dtype=np.uint8)


def test_candidate_predictions_and_order(candidate):
    _, model, _ = candidate
    result = ml.predict([face(30), face(5)])
    assert model.calls == [[30, 20, 10], [5, 20, 10]]
    assert [x["emotion"] for x in result] == ["angry", "neutral"]
    logits = torch.tensor([[3., 0, 0, 0, 2, 0, 0], [.5, 0, 0, 0, 2, 0, 0]])
    assert [x["confidence"] for x in result] == pytest.approx(logits.softmax(-1).max(-1).values.tolist())
    assert all(set(x) == {"emotion", "confidence"} for x in result)


def test_candidate_cache(candidate):
    path, _, _ = candidate
    assert ml._get_v33(str(path)) is ml._get_v33(str(path))


def test_bad_head_hash(candidate):
    path, _, _ = candidate
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        ml.predict([face()])


def test_missing_head(candidate):
    path, _, _ = candidate
    path.unlink()
    with pytest.raises(FileNotFoundError):
        ml.predict([face()])


@pytest.mark.parametrize("bad", ["classes", "shape", "nonfinite", "dtype"])
def test_bad_arrays(candidate, bad):
    _, _, save = candidate
    if bad == "classes":
        save(classes=ml.V33_CLASSES[::-1])
    elif bad == "shape":
        save(w=np.zeros((7, 2), dtype=np.float32))
    elif bad == "nonfinite":
        save(b=np.full(7, np.nan, dtype=np.float32))
    else:
        save(w=np.zeros((7, 1408), dtype=np.float64))
    with pytest.raises(ValueError, match="Invalid V33.1"):
        ml.predict([face()])


def test_bad_backbone(candidate, monkeypatch):
    monkeypatch.setattr(ml, "V33_BACKBONE_SHA256", "wrong")
    with pytest.raises(RuntimeError, match="fingerprint"):
        ml.predict([face()])


def test_bad_class_order(candidate):
    _, model, _ = candidate
    model.idx_to_emotion_class[0], model.idx_to_emotion_class[1] = model.idx_to_emotion_class[1], model.idx_to_emotion_class[0]
    with pytest.raises(RuntimeError, match="class order"):
        ml.predict([face()])


def test_empty_candidate_does_not_load(candidate, monkeypatch):
    def fail(*args):
        raise AssertionError("must not load")
    monkeypatch.setattr(ml, "_get_v33", fail)
    assert ml.predict([]) == []
    with pytest.raises(ValueError):
        ml.predict([np.zeros((0, 2, 3), dtype=np.uint8)])


def test_baseline_after_unset(candidate, monkeypatch):
    monkeypatch.delenv(ml.V33_WEIGHTS_ENV)
    class Baseline:
        def predict_emotions(self, images, logits=False):
            return ["Neutral"], np.array([[.1, .9]])
    monkeypatch.setattr(ml, "_get_model", lambda: Baseline())
    assert ml.predict([face()]) == [{"emotion": "neutral", "confidence": .9}]



def test_v35_offset_and_rollback(candidate, monkeypatch):
    path, _, _ = candidate
    monkeypatch.delenv(ml.V35_MODE_ENV, raising=False)
    original = ml.predict([face(22), face(30)])
    cached_bias = ml._get_v33(str(path))[3].clone()
    monkeypatch.setenv(ml.V35_MODE_ENV, "1")
    result = ml.predict([face(22), face(30)])
    assert [x["emotion"] for x in original] == ["angry", "angry"]
    assert [x["emotion"] for x in result] == ["neutral", "angry"]
    logits = torch.tensor([[2.2, 0, 0, 0, 2.375, 0, 0], [3., 0, 0, 0, 2.375, 0, 0]])
    assert [x["confidence"] for x in result] == pytest.approx(logits.softmax(-1).max(-1).values.tolist())
    assert torch.equal(ml._get_v33(str(path))[3], cached_bias)
    monkeypatch.setenv(ml.V35_MODE_ENV, "0")
    assert ml.predict([face(22), face(30)]) == original


def test_v35_requires_head(candidate, monkeypatch):
    monkeypatch.setenv(ml.V35_MODE_ENV, "1")
    monkeypatch.delenv(ml.V33_WEIGHTS_ENV)
    with pytest.raises(ValueError, match="V35 requires"):
        ml.predict([face()])


def test_v35_rejects_unknown_mode(candidate, monkeypatch):
    monkeypatch.setenv(ml.V35_MODE_ENV, "0.5")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        ml.predict([face()])
