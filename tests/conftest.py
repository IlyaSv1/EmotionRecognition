import os
import subprocess

import imageio_ffmpeg
import pytest


@pytest.fixture(autouse=True)
def isolate_runtime_configuration(monkeypatch):
    # Тесты должны проходить и из терминала, настроенного для GPU-прогонов.
    for name in ("EMOTION_DEVICE", "EMOTION_TORCH_THREADS", "EMOTION_STREAM_FPS",
                 "EMOTION_STREAM_BATCH", "EMOTION_DETECTOR_MAX_SIDE",
                 "EMOTION_ML_V33_WEIGHTS", "EMOTION_ML_V35",
                 "EMOTION_ML_AN36_HEAD", "EMOTION_ML_AN36_PAIR", "EMOTION_DETECTOR_SCORE_THRESHOLD"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def video_factory(tmp_path_factory):
    directory = tmp_path_factory.mktemp("media")
    counter = 0

    def create(*, codec="libx264", fps=10, duration=1.2, size="160x120"):
        nonlocal counter
        counter += 1
        path = directory / f"sample-{counter}.mp4"
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", f"color=c=blue:s={size}:r={fps}", "-t", str(duration),
             "-an", "-c:v", codec, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            check=True, timeout=30, capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return path.read_bytes()

    return create


@pytest.fixture(scope="session")
def valid_video(video_factory):
    return video_factory()
