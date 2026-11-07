import threading
import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.analysis import StubAnalyzer
from app.config import Settings
from app.main import create_app


def upload(client, data, filename="example.mp4"):
    return client.post("/api/videos", files={"file": (filename, data, "video/mp4")})


def submit(client, data):
    response = upload(client, data)
    assert response.status_code == 201, response.text
    response = client.post("/api/jobs", json=response.json())
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def wait_for_job(client, job_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        if response.json()["status"] in {"completed", "failed"}:
            return response.json()
        time.sleep(0.02)
    pytest.fail("Обработка задачи не завершилась за 15 секунд")


def test_upload_analyze_download_and_range(tmp_path, valid_video):
    with TestClient(create_app(Settings(storage_dir=tmp_path))) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.get("/openapi.json").status_code == 200
        job_id = submit(client, valid_video)
        state = wait_for_job(client, job_id)
        assert state["status"] == "completed", state
        assert state["processed_frames"] == state["total_frames"] == 3
        result = client.get(state["result_url"])
        assert result.status_code == 200
        data = result.json()
        assert data["job_id"] == job_id
        assert data["analysis_mode"] == "stub"
        assert [frame["timestamp_ms"] for frame in data["frames"]] == [0, 500, 1000]
        assert all(frame["faces"] == [] for frame in data["frames"])
        output = client.get(state["video_url"])
        assert output.status_code == 200
        assert output.headers["content-type"] == "video/mp4"
        assert b"ftyp" in output.content[:32]
        partial = client.get(state["video_url"], headers={"Range": "bytes=0-31"})
        assert partial.status_code == 206
        assert partial.content == output.content[:32]
        assert client.get(state["result_url"]).json() == data


@pytest.mark.parametrize("filename,data,status,code", [
    ("video.txt", b"invalid", 415, "UNSUPPORTED_FORMAT"),
    ("video.mp4", b"invalid", 415, "UNSUPPORTED_FORMAT"),
    ("video.mp4", b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32, 422, "UNREADABLE_VIDEO"),
    ("video.mp4", b"", 422, "EMPTY_VIDEO"),
    ("video.mp4", b"a" * 1025, 413, "FILE_TOO_LARGE"),
])
def test_upload_errors_clean_partial_files(tmp_path, filename, data, status, code):
    with TestClient(create_app(Settings(storage_dir=tmp_path, max_upload_bytes=1024))) as client:
        response = upload(client, data, filename)
        assert response.status_code == status
        assert response.json()["detail"]["code"] == code
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("options,status,code", [
    ({"codec": "mpeg4"}, 415, "UNSUPPORTED_CODEC"),
    ({"fps": 1}, 422, "INVALID_FPS"),
    ({"fps": 31}, 422, "INVALID_FPS"),
    ({"duration": 60.1}, 422, "VIDEO_TOO_LONG"),
    ({"size": "1922x120"}, 422, "INVALID_RESOLUTION"),
])
def test_validate_real_video_parameters(tmp_path, video_factory, options, status, code):
    data = video_factory(**options)
    with TestClient(create_app(Settings(storage_dir=tmp_path))) as client:
        response = upload(client, data)
        assert response.status_code == status, response.text
        assert response.json()["detail"]["code"] == code


def test_unknown_identifiers_and_invalid_request(tmp_path):
    with TestClient(create_app(Settings(storage_dir=tmp_path))) as client:
        assert client.post("/api/jobs", json={"video_id": str(uuid4())}).status_code == 404
        assert client.post("/api/jobs", json={"video_id": "invalid"}).status_code == 422
        for suffix in ("", "/result", "/video"):
            assert client.get(f"/api/jobs/{uuid4()}{suffix}").status_code == 404


class ControlledAnalyzer(StubAnalyzer):
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def analyze(self, *args):
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            if not self.release.wait(timeout=10):
                raise RuntimeError("Тест не освободил анализатор")
            raise RuntimeError("Смоделированная ошибка первой задачи")
        return super().analyze(*args)


def test_serial_queue_responsive_api_and_recovery_after_failure(tmp_path, valid_video):
    analyzer = ControlledAnalyzer()
    with TestClient(create_app(Settings(storage_dir=tmp_path), analyzer)) as client:
        try:
            first = submit(client, valid_video)
            assert analyzer.started.wait(timeout=3)
            second = submit(client, valid_video)
            assert client.get("/api/health").status_code == 200
            assert client.get(f"/api/jobs/{first}").json()["status"] == "processing"
            assert client.get(f"/api/jobs/{second}").json()["status"] == "queued"
            assert analyzer.calls == 1
            for extension in ("result", "video"):
                response = client.get(f"/api/jobs/{second}/{extension}")
                assert response.status_code == 409
                assert response.json()["detail"]["code"] == "RESULT_NOT_READY"
        finally:
            analyzer.release.set()
        failed = wait_for_job(client, first)
        assert failed["status"] == "failed"
        assert failed["error"]["code"] == "ANALYSIS_FAILED"
        assert failed["result_url"] is None
        assert wait_for_job(client, second)["status"] == "completed"
        assert not list(tmp_path.glob(f"result_{first.replace('-', '')}.*"))


def test_restart_invalidates_ids_and_only_cleans_managed_files(tmp_path, valid_video):
    settings = Settings(storage_dir=tmp_path)
    unrelated = tmp_path / "keep.txt"
    unrelated.write_text("Не удалять", encoding="utf-8")
    with TestClient(create_app(settings)) as client:
        job_id = submit(client, valid_video)
        assert wait_for_job(client, job_id)["status"] == "completed"
        assert list(tmp_path.glob("result_*.mp4"))
    with TestClient(create_app(settings)) as client:
        assert client.get(f"/api/jobs/{job_id}").status_code == 404
        assert list(tmp_path.iterdir()) == [unrelated]
