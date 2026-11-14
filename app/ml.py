
from functools import lru_cache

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
    return EmotiEffLibRecognizer(
        engine="torch",
        model_name=MODEL_NAME,
        device="cpu",
    )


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

    model = _get_model()

    emotions, probabilities = model.predict_emotions(
        faces_rgb,
        logits=False,
    )

    results = []

    for emotion, scores in zip(
        emotions, probabilities, strict=True
    ):
        results.append({
            "emotion": EMOTION_MAP[emotion],
            "confidence": float(np.max(scores)),
        })

    return results
