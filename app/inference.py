"""Единый вызов ML для файлов и потоков, включая ленивую загрузку модели."""

from threading import Lock

from app.stream_types import Predict


def model_predict(faces_bgr):
    from app.ml import predict

    return predict(faces_bgr)


class SerializedPredict:
    def __init__(self, predict: Predict = model_predict):
        self._predict = predict
        self._lock = Lock()

    def __call__(self, faces_bgr):
        with self._lock:
            return self._predict(faces_bgr)
