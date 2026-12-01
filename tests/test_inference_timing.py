import threading
import time

import pytest

from app.inference import SerializedPredict


def test_shared_predict_measures_lock_wait_separately_from_model_work():
    entered, release, waiting = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def predict(faces):
        calls.append(faces)
        if faces == [1]:
            entered.set()
            assert release.wait(3)
        else:
            time.sleep(0.03)
        return faces

    shared = SerializedPredict(predict)
    first = threading.Thread(target=shared, args=([1],))
    measured = []

    def second_call():
        waiting.set()
        measured.append(shared.measure([2]))

    second = threading.Thread(target=second_call)
    try:
        first.start()
        assert entered.wait(3)
        second.start()
        assert waiting.wait(3)
        time.sleep(0.08)
        assert calls == [[1]]
        release.set()
        first.join(3)
        second.join(3)
        assert not first.is_alive() and not second.is_alive()
        result, wait_ms, work_ms = measured[0]
        assert result == [2]
        assert wait_ms >= 50
        assert work_ms >= 20
        assert calls == [[1], [2]]
    finally:
        release.set()
        first.join(3)
        if second.ident is not None:
            second.join(3)


@pytest.mark.parametrize('value', ['0', '-2', 'abc'])
def test_invalid_cpu_budget_is_rejected_before_model_load(monkeypatch, value):
    from app import inference
    import torch

    inference._configure_torch_threads.cache_clear()
    monkeypatch.setenv('EMOTION_TORCH_THREADS', value)
    called = []
    monkeypatch.setattr(torch, 'set_num_threads', called.append)
    try:
        with pytest.raises(ValueError):
            inference._configure_torch_threads()
        assert not called
    finally:
        inference._configure_torch_threads.cache_clear()
