from functools import lru_cache
import hashlib
import io
import os
from pathlib import Path

import torch
from torch.nn import functional as F

import cv2
import numpy as np
from emotiefflib.facial_analysis import EmotiEffLibRecognizer


MODEL_NAME = "enet_b2_7"

EMOTION_MAP = {
    "Anger": "angry",
    "Disgust": "disgust",
    "Fear": "fear",
    "Happiness": "happy",
    "Neutral": "neutral",
    "Sadness": "sad",
    "Surprise": "surprise",
}


@lru_cache(maxsize=1)
def _get_model():
    """Load the model once per process."""
    device = os.environ.get("EMOTION_DEVICE", "cpu").strip().lower()
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("EMOTION_DEVICE must be cpu, cuda or mps.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install a compatible CUDA PyTorch build and driver.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable on this machine.")
    if device != "cpu" and os.environ.get(V33_WEIGHTS_ENV):
        raise ValueError("V33/V35 GPU inference has not been validated; use EMOTION_DEVICE=cpu.")
    if device != "cpu" and (AN36_HEAD_ENV in os.environ or AN36_PAIR_ENV in os.environ):
        raise ValueError("AN36 GPU inference has not been validated; use EMOTION_DEVICE=cpu.")
    # Original weights contain CUDA storages. Loading through CPU also works
    # on MPS-only machines; the selected device is applied afterwards.
    model = EmotiEffLibRecognizer(
        engine="torch",
        model_name=MODEL_NAME,
        device="cpu",
    )
    if device != "cpu":
        model.model = model.model.to(device)
        model.device = device
    return model


# Opt-in local experiment. No model files are distributed with the repository.
V33_WEIGHTS_ENV = "EMOTION_ML_V33_WEIGHTS"
V35_MODE_ENV = "EMOTION_ML_V35"
AN36_HEAD_ENV = "EMOTION_ML_AN36_HEAD"
AN36_PAIR_ENV = "EMOTION_ML_AN36_PAIR"
V35_NEUTRAL_OFFSET = 0.375
V33_HEAD_SHA256 = "5df377edda8c3056b225411261a7cbf601bc27e92c4e682b4dbdd26a893e84c2"
V33_BACKBONE_SHA256 = "4f4d8eaa688c56f4d8585a9fe9cbd9a567ccec5b9182212f35a857647007d2b2"
V33_CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")


def _backbone_fingerprint(backbone):
    """Same tensor fingerprint algorithm as the historical training pipeline."""
    h = hashlib.sha256()
    for name, value in sorted(backbone.state_dict().items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@lru_cache(maxsize=1)
def _get_v33(path: str):
    """Load the exact verified head; never silently fall back to baseline."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != V33_HEAD_SHA256:
        raise ValueError("V33.1 head SHA-256 mismatch.")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        classes = tuple(data["classes"].tolist())
        weights = data["weights"].copy()
        bias = data["bias"].copy()
    if (classes != V33_CLASSES or weights.shape != (7, 1408)
            or bias.shape != (7,) or weights.dtype != np.float32
            or bias.dtype != np.float32 or not np.isfinite(weights).all()
            or not np.isfinite(bias).all()):
        raise ValueError("Invalid V33.1 classifier arrays or class order.")
    model = _get_model()
    if tuple(EMOTION_MAP[model.idx_to_emotion_class[i]] for i in range(7)) != V33_CLASSES:
        raise RuntimeError("HSEmotion class order differs from V33.1.")
    backbone = model.model.cpu().eval().requires_grad_(False)
    if _backbone_fingerprint(backbone) != V33_BACKBONE_SHA256:
        raise RuntimeError("HSEmotion backbone fingerprint differs from V33.1.")
    return model, backbone, torch.from_numpy(weights), torch.from_numpy(bias)


@torch.no_grad()
def _predict_v33(faces_rgb, path: str, calibrated: bool = False):
    model, backbone, weights, bias = _get_v33(path)
    x = torch.stack([model._preprocess(face) for face in faces_rgb]).cpu()
    if x.shape != (len(faces_rgb), 3, 260, 260):
        raise RuntimeError("Unexpected HSEmotion input shape for V33.1.")
    features = backbone(x)
    if features.shape != (len(faces_rgb), 1408) or not torch.isfinite(features).all():
        raise RuntimeError("Unexpected or non-finite HSEmotion features for V33.1.")
    if calibrated:
        # Exactly the V35 DEV experiment: offset the bias before F.linear.
        # Clone to keep the cached V33.1 classifier unmodified.
        bias = bias.clone()
        bias[V33_CLASSES.index("neutral")] += V35_NEUTRAL_OFFSET
    probabilities = F.linear(features, weights, bias).softmax(dim=-1)
    if not torch.isfinite(probabilities).all():
        raise RuntimeError("Non-finite V33.1 probabilities.")
    confidence, indices = probabilities.max(dim=-1)
    return [
        {"emotion": V33_CLASSES[i], "confidence": float(score)}
        for i, score in zip(indices.tolist(), confidence.tolist(), strict=True)
    ]


@torch.inference_mode()
def predict(faces_bgr: list[np.ndarray]) -> list[dict]:
    """Predict emotions for cropped BGR face images."""
    if not faces_bgr:
        return []

    faces_rgb = []

    for face in faces_bgr:
        if (
            not isinstance(face, np.ndarray)
            or face.dtype != np.uint8
            or face.ndim != 3
            or face.shape[2] != 3
            or face.shape[0] == 0
            or face.shape[1] == 0
        ):
            raise ValueError(
                "Each face must be a non-empty uint8 BGR image."
            )

        faces_rgb.append(
            cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        )

    candidate_path = os.environ.get(V33_WEIGHTS_ENV)
    mode = os.environ.get(V35_MODE_ENV, "0")
    if mode not in ("0", "1"):
        raise ValueError("EMOTION_ML_V35 must be 0 or 1.")
    an36_head = os.environ.get(AN36_HEAD_ENV)
    an36_pair = os.environ.get(AN36_PAIR_ENV)
    if an36_head is not None or an36_pair is not None:
        if not an36_head or not an36_head.strip() or not an36_pair or not an36_pair.strip():
            raise ValueError("AN36 requires both EMOTION_ML_AN36_HEAD and EMOTION_ML_AN36_PAIR.")
        if candidate_path or mode == "1":
            raise ValueError("AN36 cannot be combined with V33/V35.")
        if os.environ.get("EMOTION_DEVICE", "cpu").strip().lower() != "cpu":
            raise ValueError("AN36 requires EMOTION_DEVICE=cpu.")
        from app.ml_an36 import predict_rgb
        return predict_rgb(faces_rgb, str(Path(an36_head).resolve()), str(Path(an36_pair).resolve()))
    if mode == "1" and not candidate_path:
        raise ValueError("V35 requires EMOTION_ML_V33_WEIGHTS.")
    if candidate_path:
        return _predict_v33(faces_rgb, str(Path(candidate_path).resolve()), calibrated=mode == "1")

    model = _get_model()

    results = []
    # Ограничение относится и к файловому API с большим количеством лиц.
    # На CPU сохраняется прежний единый вызов.
    batch_size = 8 if getattr(model, "device", "cpu") != "cpu" else len(faces_rgb)
    for offset in range(0, len(faces_rgb), batch_size):
        emotions, probabilities = model.predict_emotions(faces_rgb[offset:offset + batch_size], logits=False)
        for emotion, scores in zip(emotions, probabilities, strict=True):
            results.append({
                "emotion": EMOTION_MAP[emotion],
                "confidence": float(np.max(scores)),
            })

    return results
