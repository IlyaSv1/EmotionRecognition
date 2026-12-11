"""AN36 contracts with synthetic weights; no downloaded model needed."""
import hashlib

import numpy as np
import pytest
import torch

from app import ml, ml_an36 as an


class FakeBackbone(torch.nn.Module):
    def forward(self, x):
        f = torch.zeros((len(x), 1408), dtype=torch.float32)
        f[:, 0] = x[:, 0, 0, 0]
        return f


class FakeRecognizer:
    device = "cpu"

    def __init__(self):
        self.model = FakeBackbone()
        self.idx_to_emotion_class = dict(enumerate(ml.EMOTION_MAP))
        self.calls = []

    def _preprocess(self, face):
        self.calls.append(face[0, 0].tolist())
        x = torch.zeros((3, 260, 260), dtype=torch.float32)
        x[0, 0, 0] = float(face[0, 0, 0])
        return x


def face(red=30):
    return np.full((8, 8, 3), (10, 20, red), dtype=np.uint8)


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    clear = an._load.cache_clear
    clear()
    for key in (ml.V33_WEIGHTS_ENV, ml.V35_MODE_ENV, ml.AN36_HEAD_ENV, ml.AN36_PAIR_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EMOTION_DEVICE", "cpu")
    head, pair = tmp_path / "head.npz", tmp_path / "pair.npz"
    model = FakeRecognizer()
    w = np.zeros((7, 1408), np.float32)
    w[0, 0] = .1
    b = np.array([0, -4, -4, -4, 2, -4, -4], np.float32)
    delta = np.zeros(1408, np.float32)
    delta[0] = -.1

    def save(head_classes=an.CLASSES, pair_classes=an.CLASSES,
             weights=w, bias=b, residual=delta, pair_bias=np.float32(0)):
        np.savez(head, classes=head_classes, weights=weights, bias=bias)
        np.savez(pair, classes=pair_classes, AN_delta=residual, AN_bias=pair_bias,
                 FS_delta=np.full(1408, np.nan))  # deliberately ignored by AN36
        monkeypatch.setattr(an, "HEAD_SHA256", hashlib.sha256(head.read_bytes()).hexdigest())
        monkeypatch.setattr(an, "PAIR_SHA256", hashlib.sha256(pair.read_bytes()).hexdigest())

    save()
    monkeypatch.setenv(ml.AN36_HEAD_ENV, str(head))
    monkeypatch.setenv(ml.AN36_PAIR_ENV, str(pair))
    monkeypatch.setattr(an, "BACKBONE_SHA256", ml._backbone_fingerprint(model.model))
    monkeypatch.setattr(ml, "_get_model", lambda: model)
    yield head, pair, model, save
    clear()


def test_predict_order_rgb_and_cache(candidate):
    head, pair, model, _ = candidate
    result = ml.predict([face(30), face(5)])
    assert model.calls == [[30, 20, 10], [5, 20, 10]]
    assert [r["emotion"] for r in result] == ["neutral", "neutral"]
    assert all(set(r) == {"emotion", "confidence"} and 0 <= r["confidence"] <= 1 for r in result)
    assert an._load(str(head), str(pair)) is an._load(str(head), str(pair))
    assert ml.predict([face(5), face(30)]) == result[::-1]


def test_pair_rules_and_probability_mass():
    # Each row has independent base logits and an independent residual score.
    # 0: valid angry -> neutral; 1: non-AN top2; 2: unchanged winner;
    # 3: small correction without a winner change; 4: neutral -> angry.
    logits = np.array([[3, -5, -5, -5, 2, -5, -5],
                       [3, -5, 2.5, -5, 2, -5, -5],
                       [3, -5, -5, -5, 2, -5, -5],
                       [3, -5, 2.8, -5, 2.9, -5, -5],
                       [2, -5, -5, -5, 3, -5, -5]], np.float32)
    x = np.eye(5, dtype=np.float32)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    q = an._apply_an(x, logits.T, np.zeros(7, np.float32),
                     np.array([-4, -4, 1, -.05, 4], np.float32), 0.)
    assert q.argmax(1).tolist() == [4, 0, 0, 0, 0]
    np.testing.assert_array_equal(q[[1, 2, 3]], p[[1, 2, 3]])
    np.testing.assert_array_equal(q[:, [1, 2, 3, 5, 6]], p[:, [1, 2, 3, 5, 6]])
    np.testing.assert_allclose(q[:, [0, 4]].sum(1), p[:, [0, 4]].sum(1), atol=1e-6)
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("missing", [True, False])
def test_missing_or_changed_file(candidate, which, missing):
    path = candidate[which]
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"not the frozen file")
    with pytest.raises(FileNotFoundError if missing else ValueError):
        ml.predict([face()])


@pytest.mark.parametrize("kwargs", [
    {"head_classes": an.CLASSES[::-1]}, {"pair_classes": an.CLASSES[::-1]},
    {"weights": np.zeros((7, 2), np.float32)}, {"bias": np.full(7, np.nan)},
    {"residual": np.zeros(2)}, {"residual": np.full(1408, np.inf)},
    {"pair_bias": np.array([1., 2.])}, {"pair_bias": np.nan},
])
def test_invalid_arrays_or_classes(candidate, kwargs):
    candidate[3](**kwargs)
    with pytest.raises(ValueError):
        ml.predict([face()])


@pytest.mark.parametrize("key", [ml.AN36_HEAD_ENV, ml.AN36_PAIR_ENV])
def test_partial_configuration(candidate, monkeypatch, key):
    monkeypatch.delenv(key)
    with pytest.raises(ValueError, match="requires both"):
        ml.predict([face()])


@pytest.mark.parametrize("key,value", [(ml.V33_WEIGHTS_ENV, "old.npz"), (ml.V35_MODE_ENV, "1")])
def test_conflicting_configuration(candidate, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="cannot be combined"):
        ml.predict([face()])


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_gpu_rejected_without_loading(candidate, monkeypatch, device):
    monkeypatch.setenv("EMOTION_DEVICE", device)
    def fail():
        raise AssertionError("must not load a model")
    monkeypatch.setattr(ml, "_get_model", fail)
    with pytest.raises(ValueError, match="requires EMOTION_DEVICE=cpu"):
        ml.predict([face()])


def test_cached_gpu_model_rejected(candidate):
    candidate[2].device = "cuda"
    with pytest.raises(RuntimeError, match="CPU model"):
        ml.predict([face()])


def test_backbone_fingerprint(candidate, monkeypatch):
    monkeypatch.setattr(an, "BACKBONE_SHA256", "wrong")
    with pytest.raises(RuntimeError, match="fingerprint"):
        ml.predict([face()])


def test_backbone_class_order(candidate):
    order = candidate[2].idx_to_emotion_class
    order[0], order[4] = order[4], order[0]
    with pytest.raises(RuntimeError, match="class order"):
        ml.predict([face()])


def test_empty_or_invalid_batch_never_loads(candidate, monkeypatch):
    def fail(*args):
        raise AssertionError("must not load")
    monkeypatch.setattr(an, "_load", fail)
    assert ml.predict([]) == []
    with pytest.raises(ValueError):
        ml.predict([np.zeros((0, 3, 3), np.uint8)])


def test_rollback_to_original(candidate, monkeypatch):
    ml.predict([face()])
    monkeypatch.delenv(ml.AN36_HEAD_ENV)
    monkeypatch.delenv(ml.AN36_PAIR_ENV)
    class Original:
        def predict_emotions(self, images, logits=False):
            return ["Happiness"], np.array([[.9]])
    monkeypatch.setattr(ml, "_get_model", lambda: Original())
    assert ml.predict([face()]) == [{"emotion": "happy", "confidence": .9}]
