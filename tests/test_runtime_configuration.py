import os

import pytest


@pytest.fixture(scope="module", autouse=True)
def configured_an36_environment():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("EMOTION_ML_AN36_HEAD", "external-head.npz")
        monkeypatch.setenv("EMOTION_ML_AN36_PAIR", "external-pair.npz")
        yield


def test_an36_environment_is_isolated():
    assert "EMOTION_ML_AN36_HEAD" not in os.environ
    assert "EMOTION_ML_AN36_PAIR" not in os.environ
