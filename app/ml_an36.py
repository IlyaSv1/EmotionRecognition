"""Opt-in, CPU-only V55.10 + V55.36 Angry/Neutral residual (AN36).

Numerical rule follows the frozen replay and benchmark adapter. FS residual
is deliberately unused. No training, fallback or changes to the backbone.
"""
from functools import lru_cache
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit


HEAD_SHA256 = "679fc59b47503669e11958342e1b3a4d31e344ac845c2b77fc3782fbc353b4ab"
PAIR_SHA256 = "8f3bff18af61ac63a50c1704ba8688e2b24fb37f3c034e26a299bb9155d80b14"
BACKBONE_SHA256 = "4f4d8eaa688c56f4d8585a9fe9cbd9a567ccec5b9182212f35a857647007d2b2"
CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")


def _read_verified(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"AN36 weights SHA-256 mismatch: {path}")
    return raw


def _valid_array(value, shape):
    return value.shape == shape and value.dtype.kind == "f" and np.isfinite(value).all()


@lru_cache(maxsize=1)
def _load(head_path, pair_path):
    from app import ml

    head_raw = _read_verified(head_path, HEAD_SHA256)
    pair_raw = _read_verified(pair_path, PAIR_SHA256)
    with np.load(io.BytesIO(head_raw), allow_pickle=False) as data:
        if tuple(data["classes"].tolist()) != CLASSES:
            raise ValueError("AN36 head class order mismatch.")
        weights, bias = data["weights"].copy(), data["bias"].copy()
    with np.load(io.BytesIO(pair_raw), allow_pickle=False) as data:
        if tuple(data["classes"].tolist()) != CLASSES:
            raise ValueError("AN36 pair class order mismatch.")
        delta, pair_bias = data["AN_delta"].copy(), data["AN_bias"].copy()
    if (not _valid_array(weights, (7, 1408)) or not _valid_array(bias, (7,))
            or not _valid_array(delta, (1408,)) or pair_bias.size != 1
            or pair_bias.dtype.kind != "f" or not np.isfinite(pair_bias).all()):
        raise ValueError("Invalid AN36 classifier arrays.")
    model = ml._get_model()
    if str(getattr(model, "device", "cpu")) != "cpu":
        raise RuntimeError("AN36 requires a CPU model; restart with EMOTION_DEVICE=cpu.")
    if tuple(ml.EMOTION_MAP[model.idx_to_emotion_class[i]] for i in range(7)) != CLASSES:
        raise RuntimeError("HSEmotion class order differs from AN36.")
    backbone = model.model.cpu().eval().requires_grad_(False)
    if ml._backbone_fingerprint(backbone) != BACKBONE_SHA256:
        raise RuntimeError("HSEmotion backbone fingerprint differs from AN36.")
    return model, backbone, weights, bias, delta, float(pair_bias.item())


def _apply_an(features, weights, bias, delta, pair_bias):
    # Keep the exact NumPy/SciPy computation from the verified adapter.
    z = features @ weights.T + bias
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    a, b = 0, 4
    top = np.argsort(-p, axis=1, kind="stable")[:, :2]
    route = ((top == a) | (top == b)).all(1)
    margin = np.log(np.maximum(p[:, a], 1e-30)) - np.log(np.maximum(p[:, b], 1e-30))
    score = expit(margin + features @ delta + pair_bias)
    mass = p[:, a] + p[:, b]
    out = p.copy()
    out[route, a] = mass[route] * score[route]
    out[route, b] = mass[route] - out[route, a]
    old, new = p.argmax(1), out.argmax(1)
    take = route & (new != old) & np.isin(new, [a, b])
    out[~take] = p[~take]
    other = [1, 2, 3, 5, 6]
    if (not np.array_equal(out[:, other], p[:, other])
            or not np.allclose(out.sum(1), p.sum(1), atol=1e-6)
            or not np.isfinite(out).all()):
        raise RuntimeError("AN36 probability invariant failed.")
    return out


@torch.inference_mode()
def predict_rgb(faces_rgb, head_path, pair_path):
    """Classify already validated, RGB-converted face crops in input order."""
    if not faces_rgb:
        return []
    model, backbone, weights, bias, delta, pair_bias = _load(head_path, pair_path)
    inputs = torch.stack([model._preprocess(face) for face in faces_rgb]).cpu()
    if inputs.shape != (len(faces_rgb), 3, 260, 260):
        raise RuntimeError("Unexpected HSEmotion input shape for AN36.")
    features = backbone(inputs)
    if features.shape != (len(faces_rgb), 1408) or not torch.isfinite(features).all():
        raise RuntimeError("Unexpected or non-finite HSEmotion features for AN36.")
    p = _apply_an(features.detach().cpu().numpy(), weights, bias, delta, pair_bias)
    return [{"emotion": CLASSES[int(i)], "confidence": float(row[i])}
            for row, i in zip(p, p.argmax(1), strict=True)]
