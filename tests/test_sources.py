from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import threading
import time
from uuid import UUID, uuid4

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.analysis import StubAnalyzer
from app.config import Settings
from app.main import create_app
from app.source_schemas import SourceList, SourceView
from app.stream_types import SourceStats, StreamErrorEvent, StreamFrameEvent, StreamStateEvent


class FakeRuntime:
    """Управляемый runtime: события приходят из потока, как в #25."""

    def __init__(self, predict):
        self.predict = predict
        self.starts = []
        self.stops = []
        self.emitters = {}
        self.closed = 0
        self.stop_entered = threading.Event()
        self.release_stop = threading.Event()
        self.release_stop.set()
        self.fail_start = False
        self.fail_stop = False

    def start(self, config, emit):
        self.starts.append(config)
        self.emitters[config.run_id] = emit
        if self.fail_start:
            raise RuntimeError("rtsp://user:private-password@localhost/camera")
        emit(StreamStateEvent(source_id=config.source_id, run_id=config.run_id, state="running"))

    def stop(self, source_id, run_id, timeout=10.0):
        self.stops.append((source_id, run_id))
        self.stop_entered.set()
        if self.fail_stop or not self.release_stop.wait(timeout=3):
            raise TimeoutError("rtsp://user:private-password@localhost/camera")

    def close(self, timeout=10.0):
        self.closed += 1

    def emit(self, event):
        # Имитируем callback из настоящего рабочего потока, не из HTTP loop.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(self.emitters[event.run_id], event).result(timeout=3)


@pytest.fixture
def source_client(tmp_path):
    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), runtime_factory=FakeRuntime)
    with TestClient(app) as client:
        runtime = app.state.sources.runtime
        try:
            yield client, runtime
        finally:
            runtime.release_stop.set()
            runtime.fail_stop = False


def create_source(client, **fields):
    payload = {"name": " Камера 1 ", "kind": "rtsp", "url": "rtsp://user:private-password@localhost:8554/camera"}
    payload.update(fields)
    response = client.post("/api/sources", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


def start_source(client, source_id):
    response = client.post(f"/api/sources/{source_id}/start")
    assert response.status_code == 202, response.text
    return response.json()


def get_source(client, source_id):
    response = client.get(f"/api/sources/{source_id}")
    assert response.status_code == 200, response.text
    return response.json()


def wait_state(client, source_id, expected):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        state = get_source(client, source_id)
        if state["state"] == expected:
            return state
        time.sleep(0.01)
    pytest.fail(f"Источник не перешёл в {expected}: {state}")


def frame(config, sequence=0, *, age_ms=0, faces=None):
    image = np.full((60, 80, 3), sequence % 255, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    completed = time.monotonic_ns() - int(age_ms * 1_000_000)
    return StreamFrameEvent(
        source_id=config.source_id, run_id=config.run_id, sequence=sequence,
        timestamp_ms=sequence * 100, media_timestamp_ms=sequence * 100,
        captured_at=datetime.now(timezone.utc), received_monotonic_ns=completed - 50_000_000,
        completed_monotonic_ns=completed, width=80, height=60,
        faces=faces or [], preview_jpeg=encoded.tobytes(),
        stats=SourceStats(decoded_frames=sequence + 1, selected_frames=sequence + 1, processed_frames=sequence + 1),
    )


def test_source_crud_limit_and_no_credentials_in_responses(source_client):
    client, _ = source_client
    ids = []
    for _ in range(20):
        data = create_source(client)
        ids.append(data["source_id"])
        assert data["name"] == "Камера 1"
        assert data["state"] == "stopped" and data["run_id"] is None
        assert data["latest_result"] is None and data["stale"]
        assert "url" not in data and "private-password" not in str(data)
    assert len(set(ids)) == 20
    response = client.post("/api/sources", json={"name": "21", "kind": "rtsp", "url": "rtsp://localhost/camera"})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "SOURCE_LIMIT_REACHED"
    items = client.get("/api/sources").json()["items"]
    assert len(items) == 20 and "private-password" not in str(items)
    assert client.delete(f"/api/sources/{ids[0]}").status_code == 204
    assert client.get(f"/api/sources/{ids[0]}").status_code == 404
    assert create_source(client)["source_id"] not in ids


@pytest.mark.parametrize("payload", [
    {"name": " ", "kind": "rtsp", "url": "rtsp://localhost/camera"},
    {"name": "a" * 101, "kind": "rtsp", "url": "rtsp://localhost/camera"},
    {"name": "1", "kind": "rtsp"},
    {"name": "1", "kind": "video"},
    {"name": "1", "kind": "other", "url": "rtsp://user:private-password@localhost/camera"},
    {"name": "1", "kind": "rtsp", "url": "http://user:private-password@localhost/camera"},
    {"name": "1", "kind": "rtsp", "url": "rtsp://user:private-password@/camera"},
    {"name": "1", "kind": "rtsp", "url": "rtsp://user:private-password@localhost:99999/camera"},
    {"name": "1", "kind": "rtsp", "url": "rtsp://user:private-password@localhost/\ncamera"},
    {"name": "1", "kind": "rtsp", "url": "rtsp://user:private-password@localhost/camera", "video_id": str(uuid4())},
    {"name": "1", "kind": "video", "url": "rtsp://user:private-password@localhost/camera", "video_id": str(uuid4())},
    {"name": "1", "kind": "video", "video_id": "invalid"},
    {"name": "1", "kind": "video", "path": "C:/private-password.mp4"},
])
def test_source_validation_does_not_return_password(source_client, payload):
    client, _ = source_client
    response = client.post("/api/sources", json=payload)
    assert response.status_code == 422, response.text
    assert "private-password" not in response.text
    assert client.get("/api/sources").json() == {"items": []}


@pytest.mark.parametrize("url", ["rtsp://localhost/camera", "rtsps://user:password@[::1]:8554/camera"])
def test_supported_rtsp_urls(source_client, url):
    assert create_source(source_client[0], url=url)["kind"] == "rtsp"


def test_file_source_resolves_only_an_uploaded_video(source_client, valid_video):
    client, runtime = source_client
    response = client.post("/api/sources", json={"name": "Файл", "kind": "video", "video_id": str(uuid4())})
    assert response.status_code == 404 and response.json()["detail"]["code"] == "VIDEO_NOT_FOUND"
    uploaded = client.post("/api/videos", files={"file": ("video.mp4", valid_video, "video/mp4")})
    video_id = uploaded.json()["video_id"]
    created = create_source(client, kind="video", url=None, video_id=video_id)
    start_source(client, created["source_id"])
    config = runtime.starts[0]
    path = Path(config.uri)
    assert path.is_absolute() and path.is_file()
    assert path.name == f"video_{UUID(video_id).hex}.mp4"
    assert "uri" not in get_source(client, created["source_id"])


def test_unknown_source_and_invalid_identifiers(source_client):
    client, _ = source_client
    source_id = uuid4()
    responses = [client.get(f"/api/sources/{source_id}"), client.delete(f"/api/sources/{source_id}"),
                 client.post(f"/api/sources/{source_id}/start"), client.post(f"/api/sources/{source_id}/stop"),
                 client.get(f"/api/sources/{source_id}/preview?run_id={uuid4()}&sequence=0")]
    assert all(r.status_code == 404 and r.json()["detail"]["code"] == "SOURCE_NOT_FOUND" for r in responses)
    assert client.get("/api/sources/invalid").status_code == 422


def test_latest_frame_preview_and_out_of_order_events(source_client):
    client, runtime = source_client
    source_id = create_source(client)["source_id"]
    start_source(client, source_id)
    config = runtime.starts[0]
    response = client.get(f"/api/sources/{source_id}/preview?run_id={config.run_id}&sequence=0")
    assert response.status_code == 409 and response.json()["detail"]["code"] == "PREVIEW_NOT_READY"
    event = frame(config, sequence=2, faces=[{"bbox": [5, 5, 30, 40], "emotion": "happy", "confidence": 0.8}])
    runtime.emit(event)
    data = get_source(client, source_id)
    assert data["state"] == "running" and not data["stale"]
    result = data["latest_result"]
    assert result["sequence"] == 2 and result["processing_latency_ms"] == 50.0
    assert result["faces"][0]["emotion"] == "happy"
    assert result["captured_at"].endswith("Z") and result["processed_at"].endswith("Z")
    preview = client.get(result["preview_url"])
    assert preview.status_code == 200 and preview.headers["content-type"] == "image/jpeg"
    assert preview.headers["cache-control"] == "no-store" and preview.content == event.preview_jpeg
    runtime.emit(frame(config, sequence=1))
    runtime.emit(frame(config, sequence=2))
    assert get_source(client, source_id)["latest_result"] == result
    newer = frame(config, sequence=3)
    runtime.emit(newer)
    assert client.get(result["preview_url"]).json()["detail"]["code"] == "PREVIEW_REPLACED"
    listed = client.get("/api/sources").json()["items"][0]
    assert listed["latest_result"]["sequence"] == 3 and listed["latest_result"]["faces"] == []


def test_stale_reconnect_recovery_and_heartbeat(source_client):
    client, runtime = source_client
    source_id = create_source(client)["source_id"]
    start_source(client, source_id)
    config = runtime.starts[0]
    runtime.emit(frame(config, age_ms=6000))
    assert get_source(client, source_id)["stale"]
    runtime.emit(frame(config, sequence=1))
    assert not get_source(client, source_id)["stale"]
    runtime.emit(StreamErrorEvent(source_id=config.source_id, run_id=config.run_id, code="READ_TIMEOUT",
                                 message="rtsp://user:private-password@localhost", retryable=True,
                                 stats=SourceStats(decoded_frames=8, reconnects=1)))
    data = get_source(client, source_id)
    assert data["state"] == "reconnecting" and data["stale"] and data["error"]["retryable"]
    assert data["stats"]["reconnects"] == 1 and "private-password" not in str(data)
    runtime.emit(StreamStateEvent(source_id=config.source_id, run_id=config.run_id, state="running"))
    data = get_source(client, source_id)
    assert data["error"] is None and not data["stale"]
    assert data["stats"]["decoded_frames"] == 8  # Поздний heartbeat не уменьшает счётчики.


def test_capture_time_is_serialized_in_utc(source_client):
    client, runtime = source_client
    source_id = create_source(client)["source_id"]
    start_source(client, source_id)
    event = frame(runtime.starts[0])
    local_time = event.captured_at.astimezone(timezone(timedelta(hours=3)))
    runtime.emit(event.model_copy(update={"captured_at": local_time}))
    captured = get_source(client, source_id)["latest_result"]["captured_at"]
    assert captured.endswith("Z") and datetime.fromisoformat(captured) == local_time


@pytest.mark.parametrize("state_first", [True, False])
def test_terminal_error_details_survive_event_order(source_client, state_first):
    client, runtime = source_client
    source_id = create_source(client)["source_id"]
    start_source(client, source_id)
    config = runtime.starts[0]
    state = StreamStateEvent(source_id=config.source_id, run_id=config.run_id, state="failed")
    error = StreamErrorEvent(source_id=config.source_id, run_id=config.run_id, code="INFERENCE_FAILED",
                             message="Ошибка распознавания", retryable=False)
    for event in ([state, error] if state_first else [error, state]):
        runtime.emit(event)
    data = get_source(client, source_id)
    assert data["state"] == "failed" and data["error"]["code"] == "INFERENCE_FAILED"
    assert not data["error"]["retryable"]


def test_parallel_start_stop_and_rejected_late_frames(source_client):
    client, runtime = source_client
    source_id = create_source(client)["source_id"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda _: client.post(f"/api/sources/{source_id}/start"), range(8)))
    assert all(r.status_code == 202 for r in responses)
    assert len(runtime.starts) == 1 and len({r.json()["run_id"] for r in responses}) == 1
    config = runtime.starts[0]
    runtime.emit(frame(config))
    before = get_source(client, source_id)["latest_result"]
    runtime.release_stop.clear()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda _: client.post(f"/api/sources/{source_id}/stop"), range(8)))
        assert all(r.status_code == 202 and r.json()["state"] == "stopping" for r in responses)
        assert runtime.stop_entered.wait(timeout=1)
        assert len(runtime.stops) == 1
        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.post(f"/api/sources/{source_id}/start").status_code == 409
        assert client.delete(f"/api/sources/{source_id}").status_code == 409
        runtime.emit(frame(config, sequence=3))
        runtime.emit(StreamStateEvent(source_id=config.source_id, run_id=config.run_id, state="stopped",
                                     stats=SourceStats(dropped_frames=2)))
        assert get_source(client, source_id)["latest_result"] == before
    finally:
        runtime.release_stop.set()
    stopped = wait_state(client, source_id, "stopped")
    assert stopped["latest_result"] == before and stopped["stale"]
    assert stopped["stats"]["dropped_frames"] == 2
    assert client.post(f"/api/sources/{source_id}/stop").json()["state"] == "stopped"
    assert len(runtime.stops) == 1
    restarted = start_source(client, source_id)
    assert restarted["run_id"] != str(config.run_id) and restarted["latest_result"] is None
    assert all(value == 0 for value in restarted["stats"].values())
    runtime.emit(frame(config, sequence=100))
    assert get_source(client, source_id)["latest_result"] is None
    response = client.get(before["preview_url"])
    assert response.status_code == 409 and response.json()["detail"]["code"] == "PREVIEW_REPLACED"


def test_failure_isolation_and_restart(source_client):
    client, runtime = source_client
    first = create_source(client)["source_id"]
    second = create_source(client)["source_id"]
    start_source(client, first)
    start_source(client, second)
    config = runtime.starts[0]
    runtime.emit(StreamErrorEvent(source_id=config.source_id, run_id=config.run_id, code="INFERENCE_FAILED",
                                 message="Ошибка", retryable=False))
    assert get_source(client, first)["state"] == "failed"
    assert get_source(client, second)["state"] == "running"
    assert start_source(client, first)["run_id"] != str(config.run_id)
    runtime.emit(StreamErrorEvent(source_id=config.source_id, run_id=config.run_id, code="INFERENCE_FAILED",
                                 message="Поздняя ошибка", retryable=False))
    assert get_source(client, first)["state"] == "running"


def test_failed_stop_blocks_restart_and_delete_until_confirmed(source_client, caplog):
    client, runtime = source_client
    source_id = create_source(client)["source_id"]
    start_source(client, source_id)
    runtime.fail_stop = True
    client.post(f"/api/sources/{source_id}/stop")
    failed = wait_state(client, source_id, "failed")
    assert failed["error"]["code"] == "STOP_TIMEOUT"
    assert "private-password" not in str(failed) and "private-password" not in caplog.text
    assert client.post(f"/api/sources/{source_id}/start").status_code == 409
    assert client.delete(f"/api/sources/{source_id}").status_code == 409
    runtime.fail_stop = False
    client.post(f"/api/sources/{source_id}/stop")
    wait_state(client, source_id, "stopped")
    assert start_source(client, source_id)["state"] in {"starting", "running"}


def test_start_exception_is_safe_and_requires_cleanup(source_client, caplog):
    client, runtime = source_client
    source_id = create_source(client)["source_id"]
    runtime.fail_start = True
    data = start_source(client, source_id)
    assert data["state"] == "failed" and data["error"]["code"] == "CONNECT_FAILED"
    assert "private-password" not in str(data) and "private-password" not in caplog.text
    assert client.post(f"/api/sources/{source_id}/start").status_code == 409
    client.post(f"/api/sources/{source_id}/stop")
    wait_state(client, source_id, "stopped")
    runtime.fail_start = False
    assert start_source(client, source_id)["state"] in {"starting", "running"}


def test_missing_runtime_does_not_simulate_analysis(tmp_path):
    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), runtime_factory=lambda predict: None)
    with TestClient(app) as client:
        source_id = create_source(client)["source_id"]
        response = client.post(f"/api/sources/{source_id}/start")
        assert response.status_code == 503 and response.json()["detail"]["code"] == "RUNTIME_NOT_AVAILABLE"
        assert get_source(client, source_id)["state"] == "stopped"
        assert client.get("/api/health").status_code == 200


def test_default_factory_automatically_connects_the_runtime(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import app.main

    def module(name):
        assert name == "app.streaming"
        return SimpleNamespace(StreamRuntime=FakeRuntime)

    monkeypatch.setattr(app.main, "import_module", module)
    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer())
    with TestClient(app) as client:
        source_id = create_source(client)["source_id"]
        start_source(client, source_id)
        assert get_source(client, source_id)["state"] == "running"
        assert len(app.state.sources.runtime.starts) == 1


def test_video_removed_before_start_is_rejected(source_client, valid_video):
    client, runtime = source_client
    video_id = client.post("/api/videos", files={"file": ("video.mp4", valid_video, "video/mp4")}).json()["video_id"]
    source_id = create_source(client, kind="video", url=None, video_id=video_id)["source_id"]
    client.app.state.service.videos[UUID(video_id)].path.unlink()
    response = client.post(f"/api/sources/{source_id}/start")
    assert response.status_code == 404 and response.json()["detail"]["code"] == "VIDEO_NOT_FOUND"
    assert get_source(client, source_id)["state"] == "stopped" and not runtime.starts


def test_runtime_stop_timeout_event_does_not_allow_duplicate_worker(source_client):
    client, runtime = source_client
    source_id = create_source(client)["source_id"]
    start_source(client, source_id)
    config = runtime.starts[0]
    runtime.emit(StreamErrorEvent(source_id=config.source_id, run_id=config.run_id, code="STOP_TIMEOUT",
                                 message="Не остановлен", retryable=False))
    assert get_source(client, source_id)["state"] == "failed"
    assert client.post(f"/api/sources/{source_id}/start").status_code == 409
    assert client.delete(f"/api/sources/{source_id}").status_code == 409
    client.post(f"/api/sources/{source_id}/stop")
    wait_state(client, source_id, "stopped")
    assert client.delete(f"/api/sources/{source_id}").status_code == 204


def test_invalid_runtime_event_is_ignored_without_leaking_credentials(source_client, caplog):
    client, runtime = source_client
    source_id = create_source(client)["source_id"]
    start_source(client, source_id)
    config = runtime.starts[0]
    invalid = frame(config).model_dump()
    invalid["faces"] = [{"bbox": [-1, 0, 20, 20], "emotion": "happy", "confidence": 0.7}]
    invalid["uri"] = "rtsp://user:private-password@localhost/camera"
    runtime.emitters[config.run_id](invalid)
    assert get_source(client, source_id)["latest_result"] is None
    assert "private-password" not in caplog.text


def test_shutdown_stops_sources_and_restart_clears_registry(tmp_path):
    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), runtime_factory=FakeRuntime)
    with TestClient(app) as client:
        runtime = app.state.sources.runtime
        ids = [create_source(client)["source_id"] for _ in range(2)]
        for source_id in ids:
            start_source(client, source_id)
    assert len(runtime.stops) == 2 and runtime.closed == 1
    with TestClient(app) as client:
        assert client.get("/api/sources").json() == {"items": []}


@pytest.mark.parametrize("path", sorted(Path("docs/examples/mvp").glob("source-*.json")))
def test_published_examples_match_public_schemas(path):
    model = SourceList if path.name == "source-list.json" else SourceView
    model.model_validate_json(path.read_text(encoding="utf-8"))


def test_shared_ml_lock_covers_file_jobs_and_releases_after_failure(tmp_path, valid_video, monkeypatch):
    from app.video import FaceDetector

    monkeypatch.setattr(FaceDetector, "detect", lambda self, image: [([0, 0, 40, 40], image[:40, :40])])
    calls = 0
    active = 0
    maximum = 0
    entered = threading.Event()
    release = threading.Event()

    def predict(crops):
        nonlocal calls, active, maximum
        calls += 1
        active += 1
        maximum = max(maximum, active)
        try:
            if calls == 1:
                entered.set()
                assert release.wait(timeout=5)
                raise RuntimeError("Первая загрузка модели не удалась")
            time.sleep(0.02)
            return [{"emotion": "neutral", "confidence": 0.7} for _ in crops]
        finally:
            active -= 1

    app = create_app(Settings(storage_dir=tmp_path), predict=predict, runtime_factory=FakeRuntime)
    with TestClient(app) as client:
        runtime = app.state.sources.runtime
        assert runtime.predict is app.state.service.analyzer.predict
        with ThreadPoolExecutor(max_workers=1) as pool:
            streaming_call = pool.submit(runtime.predict, [np.zeros((40, 40, 3), dtype=np.uint8)])
            try:
                assert entered.wait(timeout=2)
                video_id = client.post("/api/videos", files={"file": ("video.mp4", valid_video, "video/mp4")}).json()["video_id"]
                job_id = client.post("/api/jobs", json={"video_id": video_id}).json()["job_id"]
                assert client.get("/api/health").status_code == 200
                assert calls == 1
            finally:
                release.set()
            with pytest.raises(RuntimeError):
                streaming_call.result(timeout=3)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in {"completed", "failed"}:
                break
            time.sleep(0.01)
        assert job["status"] == "completed", job
        assert maximum == 1 and calls == 4
