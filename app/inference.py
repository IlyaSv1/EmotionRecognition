"""Единый вызов ML для файлов и потоков, включая ленивую загрузку модели."""

from functools import lru_cache
import logging
import os
from threading import Lock
from time import monotonic_ns

from app.stream_types import Predict


@lru_cache(maxsize=1)
def _configure_torch_threads():
    # Общий CPU-исполнитель конкурирует с декодерами. Число native-потоков
    # задаём один раз до первой обработки, а не при каждом вызове модели.
    import torch
    threads = int(os.environ.get("EMOTION_TORCH_THREADS", "1"))
    if threads < 1:
        raise ValueError("EMOTION_TORCH_THREADS должен быть положительным целым числом.")
    torch.set_num_threads(threads)
    logging.getLogger(__name__).info("CPU-инференс: torch_threads=%s", torch.get_num_threads())


def model_predict(faces_bgr):
    _configure_torch_threads()
    from app.ml import predict

    return predict(faces_bgr)


class SerializedPredict:
    def __init__(self, predict: Predict = model_predict):
        self._predict = predict
        self._lock = Lock()

    def __call__(self, faces_bgr):
        return self.measure(faces_bgr)[0]

    def measure(self, faces_bgr):
        requested = monotonic_ns()
        with self._lock:
            started = monotonic_ns()
            result = self._predict(faces_bgr)
            completed = monotonic_ns()
        return result, (started - requested) / 1e6, (completed - started) / 1e6
