"""Реальные декодеры файлов и проверки конкурентного жизненного цикла runtime."""

import multiprocessing
import threading
import time
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.analysis import StubAnalyzer
from app.config import Settings
from app.main import create_app
from app.stream_types import StreamConfig
from app.streaming import StreamRuntime


def wait_until(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Условие не выполнено за отведённое время.")


def config(path, **fields):
    return StreamConfig(source_id=uuid4(), run_id=uuid4(), kind="video", uri=str(path), **fields)


def frame_events(events, source=None):
    return [event for event in list(events) if event.type == "frame"
            and (source is None or event.source_id == source.source_id)]


@pytest.fixture
def source_file(tmp_path, video_factory):
    path = tmp_path / "input.mp4"
    path.write_bytes(video_factory(fps=8, duration=1, size="160x120"))
    return path


def test_frame_timings_cover_decode_queue_detection_and_inference(source_file, monkeypatch):
    from app.inference import SerializedPredict

    def detect(_, image):
        time.sleep(0.02)
        return [((0, 0, 20, 20), image[:20, :20])]

    def predict(crops):
        time.sleep(0.03)
        return [{"emotion": "neutral", "confidence": 0.8} for _ in crops]

    monkeypatch.setattr('app.streaming.FaceDetector.detect', detect)
    runtime = StreamRuntime(SerializedPredict(predict))
    events = []
    source = config(source_file)
    try:
        runtime.start(source, events.append)
        wait_until(lambda: bool(frame_events(events)))
        event = frame_events(events)[0]
        timings = event.timings
        assert timings.decode_ms > 0
        assert event.stats.decode_time_ms >= timings.decode_ms
        assert timings.detection_ms >= 15
        assert timings.inference_ms >= 20
        latency = (event.completed_monotonic_ns - event.received_monotonic_ns) / 1e6
        measured = sum(v for k, v in timings.model_dump().items() if k.endswith('_ms')) - timings.decode_ms
        assert measured == pytest.approx(latency, abs=0.1)
    finally:
        runtime.close()


def test_two_looping_sources_pace_timestamps_preview_and_restart(source_file):
    def predict(_):
        pytest.fail("Классификатор не должен вызываться для синего кадра без лиц.")

    runtime = StreamRuntime(predict)
    first, second = config(source_file), config(source_file)
    events = []
    try:
        runtime.start(first, events.append)
        runtime.start(first, events.append)
        runtime.start(second, events.append)
        wait_until(lambda: all(len(frame_events(events, source)) >= 5 for source in (first, second)))
        for source in (first, second):
            frames = frame_events(events, source)
            assert all(event.faces == [] for event in frames)
            assert all(a.sequence < b.sequence for a, b in zip(frames, frames[1:]))
            assert frames[-1].timestamp_ms - frames[0].timestamp_ms >= 1800
            assert any(a.media_timestamp_ms > b.media_timestamp_ms for a, b in zip(frames, frames[1:]))
            assert frames[-1].stats.decoded_frames <= 8 * (
                (time.monotonic_ns() - runtime._sources[source.source_id].started_ns) / 1e9
            ) + 2
            for event in frames:
                image = cv2.imdecode(np.frombuffer(event.preview_jpeg, np.uint8), cv2.IMREAD_COLOR)
                assert image.shape[:2] == (120, 160)
                assert (event.width, event.height) == (160, 120)
                assert event.completed_monotonic_ns >= event.received_monotonic_ns
        runtime.stop(first.source_id, first.run_id)
        old_count = len(frame_events(events, first))
        wait_until(lambda: len(frame_events(events, second)) >= 6)
        assert len(frame_events(events, first)) == old_count
        restarted = first.model_copy(update={"run_id": uuid4()})
        runtime.start(restarted, events.append)
        wait_until(lambda: any(e.type == "frame" and e.run_id == restarted.run_id for e in events))
        newest = next(e for e in events if e.type == "frame" and e.run_id == restarted.run_id)
        assert newest.sequence == 0
        assert newest.stats.processed_frames == 1
        runtime.stop(first.source_id, first.run_id)
        assert not runtime._sources[first.source_id].stopped.is_set()
    finally:
        runtime.close()
    assert not runtime._worker.is_alive()
    assert not any(p.name.startswith("decoder-") for p in multiprocessing.active_children())


def test_latest_slot_drops_old_frames_and_timeout_can_be_retried(source_file, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def detect(_, image):
        return [((0, 0, 20, 20), image[:20, :20])]

    def predict(crops):
        entered.set()
        assert release.wait(8)
        return [{"emotion": "neutral", "confidence": 0.8} for _ in crops]

    monkeypatch.setattr("app.streaming.FaceDetector.detect", detect)
    runtime = StreamRuntime(predict)
    source, events = config(source_file), []
    try:
        runtime.start(source, events.append)
        assert entered.wait(5)
        wait_until(lambda: any(e.stats.selected_frames >= 4 for e in events))
        stats = events[-1].stats
        assert stats.dropped_frames >= 2
        assert runtime._sources[source.source_id].slot is not None
        with pytest.raises(TimeoutError):
            runtime.stop(source.source_id, source.run_id, timeout=0.02)
        assert source.source_id in runtime._sources
        assert source.source_id in runtime._rotation
        with pytest.raises(RuntimeError):
            runtime.start(source.model_copy(update={"run_id": uuid4()}), events.append)
        release.set()
        runtime.stop(source.source_id, source.run_id, timeout=4)
        assert not frame_events(events)
        final = events[-1].stats
        assert final.selected_frames == final.processed_frames + final.dropped_frames
    finally:
        release.set()
        runtime.close()


def test_inference_failure_isolates_source(source_file, monkeypatch):
    monkeypatch.setattr("app.streaming.FaceDetector.detect",
                        lambda _, image: [((0, 0, 20, 20), image[:20, :20])])
    calls = 0

    def predict(crops):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("failure")
        return [{"emotion": "neutral", "confidence": 0.8} for _ in crops]

    runtime = StreamRuntime(predict)
    sources, events = [config(source_file), config(source_file)], []
    try:
        for source in sources:
            runtime.start(source, events.append)
        wait_until(lambda: any(e.type == "error" and e.code == "INFERENCE_FAILED" for e in events))
        failed = next(e.source_id for e in events if e.type == "error")
        wait_until(lambda: len([e for e in frame_events(events) if e.source_id != failed]) >= 3)
        assert not [e for e in frame_events(events) if e.source_id == failed]
        assert failed not in runtime._sources
        assert failed not in runtime._rotation
    finally:
        runtime.close()


def blocked_capture(*args):
    args[1].send(("opening",))
    time.sleep(60)


def blocked_read(config, control, metadata, guard, stopped):
    control.send(("opened",))
    guard.acquire()  # Процесс может погибнуть, удерживая межпроцессную блокировку.
    time.sleep(60)


def test_blocked_decoder_can_be_stopped_and_connect_timeout_is_bounded(source_file, monkeypatch):
    monkeypatch.setattr("app.streaming.capture_source", blocked_capture)
    runtime = StreamRuntime(lambda _: [])
    events = []
    source = config(source_file, connect_timeout_s=0.4)
    try:
        runtime.start(source, events.append)
        wait_until(lambda: any(e.type == "error" and not e.retryable for e in events))
        assert events[-1].code == "CONNECT_FAILED"
        assert source.source_id not in runtime._sources
        restarted = config(source_file)
        runtime.start(restarted, events.append)
        wait_until(lambda: runtime._sources[restarted.source_id].process is not None
                   and runtime._sources[restarted.source_id].process.pid is not None)
        started = time.monotonic()
        runtime.stop(restarted.source_id, restarted.run_id, timeout=2)
        assert time.monotonic() - started < 2
    finally:
        runtime.close()


def test_rtsp_retry_limit_and_safe_errors(monkeypatch):
    monkeypatch.setattr("app.streaming.RETRY_DELAYS", (0.02, 0.02, 0.02, 0.02))
    runtime = StreamRuntime(lambda _: [])
    events = []
    source = StreamConfig(source_id=uuid4(), run_id=uuid4(), kind="rtsp",
                          uri="rtsp://user:secret@127.0.0.1:1/missing",
                          connect_timeout_s=0.5, read_timeout_s=0.5)
    try:
        runtime.start(source, events.append)
        wait_until(lambda: any(e.type == "error" and not e.retryable for e in events), timeout=10)
        assert events[-1].stats.reconnects == 4
        assert sum(e.type == "error" and e.retryable for e in events) == 4
        assert all("secret" not in str(e) for e in events)
    finally:
        runtime.close()


def test_read_timeout_terminates_blocked_reader(source_file, monkeypatch):
    monkeypatch.setattr("app.streaming.capture_source", blocked_read)
    runtime, events = StreamRuntime(lambda _: []), []
    source = config(source_file, read_timeout_s=0.2)
    try:
        runtime.start(source, events.append)
        wait_until(lambda: any(e.type == "error" and not e.retryable for e in events))
        assert events[-1].code == "READ_TIMEOUT"
        assert source.source_id not in runtime._sources
    finally:
        runtime.close()


def test_corrupt_file_is_terminal_and_close_rejects_new_start(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"broken")
    runtime, events = StreamRuntime(lambda _: []), []
    source = config(path)
    try:
        runtime.start(source, events.append)
        wait_until(lambda: any(e.type == "error" and not e.retryable for e in events))
        assert events[-1].stats.reconnects == 0
        assert not frame_events(events)
        assert source.source_id not in runtime._sources
        assert source.source_id not in runtime._rotation
    finally:
        runtime.close()
    with pytest.raises(RuntimeError):
        runtime.start(config(path), events.append)
    runtime.close()


def test_real_runtime_connects_to_api(tmp_path, valid_video):
    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), predict=lambda _: [])
    with TestClient(app) as client:
        video_id = client.post("/api/videos", files={"file": ("input.mp4", valid_video, "video/mp4")}).json()["video_id"]
        source = client.post("/api/sources", json={
            "name": "Проверка", "kind": "video", "video_id": video_id,
        }).json()
        url = f"/api/sources/{source['source_id']}"
        assert client.post(url + "/start").status_code == 202
        wait_until(lambda: client.get(url).json()["latest_result"] is not None)
        view = client.get(url).json()
        assert view["state"] == "running" and not view["stale"]
        assert view["latest_result"]["faces"] == []
        response = client.get(view["latest_result"]["preview_url"])
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert client.post(url + "/stop").status_code == 202
        wait_until(lambda: client.get(url).json()["state"] == "stopped")


def test_fair_processing_under_overload(source_file, monkeypatch):
    monkeypatch.setattr("app.streaming.FaceDetector.detect",
                        lambda _, image: [((0, 0, 20, 20), image[:20, :20])])
    active = maximum = 0

    def predict(crops):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        try:
            time.sleep(0.2)
            return [{"emotion": "neutral", "confidence": 0.7} for _ in crops]
        finally:
            active -= 1

    runtime, events = StreamRuntime(predict), []
    sources = [config(source_file, analysis_fps=8), config(source_file, analysis_fps=8)]
    try:
        for source in sources:
            runtime.start(source, events.append)
        wait_until(lambda: all(len(frame_events(events, source)) >= 4 for source in sources))
        counts = [len(frame_events(events, source)) for source in sources]
        assert abs(counts[0] - counts[1]) <= 1
        assert maximum == 1
        for source in sources:
            frames = frame_events(events, source)
            assert frames[-1].stats.dropped_frames > 0
            assert any(b.sequence - a.sequence > 1 for a, b in zip(frames, frames[1:]))
    finally:
        runtime.close()


def changing_resolution(config, control, metadata, guard, stopped):
    from multiprocessing import shared_memory
    from app._stream_capture import DECODED, SELECTED, WIDTH, HEIGHT, RECEIVED, UTC_NS, MEDIA_MS, SEQUENCE

    control.send(("opened",))
    try:
        for sequence, (width, height) in enumerate([(160, 120), (80, 60)]):
            control.send(("format", width, height))
            memory = shared_memory.SharedMemory(name=control.recv(), track=False)
            try:
                if sequence:
                    time.sleep(0.1)  # Метаданные старого кадра временно остаются в новом буфере.
                with guard:
                    np.ndarray((height, width, 3), dtype=np.uint8, buffer=memory.buf)[:] = (255, 0, 0)
                    metadata[DECODED] = metadata[SELECTED] = sequence + 1
                    metadata[WIDTH], metadata[HEIGHT] = width, height
                    metadata[RECEIVED], metadata[UTC_NS] = time.monotonic_ns(), time.time_ns()
                    metadata[MEDIA_MS], metadata[SEQUENCE] = -1, sequence
            finally:
                memory.close()
        stopped.wait(10)
    finally:
        control.close()


def test_resolution_change_does_not_mix_shared_buffers(source_file, monkeypatch):
    monkeypatch.setattr("app.streaming.capture_source", changing_resolution)
    runtime, events = StreamRuntime(lambda _: []), []
    source = config(source_file)
    try:
        runtime.start(source, events.append)
        wait_until(lambda: any(e.width == 80 for e in frame_events(events)))
        assert not [e for e in events if e.type == "error"]
        for event in frame_events(events):
            preview = cv2.imdecode(np.frombuffer(event.preview_jpeg, np.uint8), cv2.IMREAD_COLOR)
            assert preview.shape[:2] == (event.height, event.width)
            assert preview[:, :, 0].mean() > 240
    finally:
        runtime.close()


def test_failed_sources_are_removed_from_runtime_across_api_delete_cycles(tmp_path, valid_video, monkeypatch):
    monkeypatch.setattr("app.streaming.FaceDetector.detect",
                        lambda _, image: [((0, 0, 20, 20), image[:20, :20])])

    def predict(_):
        raise RuntimeError("Ошибка анализа для проверки очистки.")

    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), predict=predict)
    with TestClient(app) as client:
        runtime = app.state.sources.runtime
        video_id = client.post("/api/videos", files={
            "file": ("input.mp4", valid_video, "video/mp4"),
        }).json()["video_id"]
        for index in range(3):
            response = client.post("/api/sources", json={
                "name": f"Ошибка {index}", "kind": "video", "video_id": video_id,
            })
            assert response.status_code == 201
            source_id = response.json()["source_id"]
            url = f"/api/sources/{source_id}"
            assert client.post(url + "/start").status_code == 202
            wait_until(lambda: client.get(url).json()["state"] == "failed")
            assert client.get(url).json()["error"]["code"] == "INFERENCE_FAILED"
            assert client.delete(url).status_code == 204
            assert client.get("/api/sources").json() == {"items": []}
            with runtime._condition:
                assert not runtime._sources
                assert not runtime._rotation
            assert not any(p.name.startswith("decoder-") for p in multiprocessing.active_children())


def test_terminal_event_allows_immediate_restart_with_same_source_id(source_file, monkeypatch):
    monkeypatch.setattr("app.streaming.FaceDetector.detect",
                        lambda _, image: [((0, 0, 20, 20), image[:20, :20])])
    calls = 0

    def predict(crops):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("Ошибка первого запуска.")
        return [{"emotion": "neutral", "confidence": 0.8} for _ in crops]

    runtime, events = StreamRuntime(predict), []
    first = config(source_file)
    restarted = first.model_copy(update={"run_id": uuid4()})
    restart_errors = []

    def emit(event):
        events.append(event)
        if event.type == "state" and event.state == "failed" and event.run_id == first.run_id:
            try:
                assert first.source_id not in runtime._sources
                assert first.source_id not in runtime._rotation
                assert not any(p.name == f"decoder-{first.source_id}"
                               for p in multiprocessing.active_children())
                runtime.start(restarted, emit)
            except Exception as error:
                restart_errors.append(error)

    try:
        runtime.start(first, emit)
        wait_until(lambda: restart_errors or any(
            event.type == "frame" and event.run_id == restarted.run_id for event in events
        ))
        assert not restart_errors
        assert runtime._sources[first.source_id].config.run_id == restarted.run_id
        assert list(runtime._rotation) == [first.source_id]
        runtime.stop(first.source_id, first.run_id)
        assert runtime._sources[first.source_id].config.run_id == restarted.run_id
    finally:
        runtime.close()


def slow_process_start(config, control, metadata, guard, stopped):
    from app._stream_capture import capture_source
    if not stopped.wait(1):
        capture_source(config, control, metadata, guard, stopped)


def test_decoder_process_start_does_not_consume_connection_timeout(source_file, monkeypatch):
    monkeypatch.setattr("app.streaming.capture_source", slow_process_start)
    runtime, events = StreamRuntime(lambda _: []), []
    source = config(source_file, connect_timeout_s=0.25)
    try:
        runtime.start(source, events.append)
        wait_until(lambda: frame_events(events) or any(e.type == "error" for e in events))
        assert not [e for e in events if e.type == "error"]
        assert frame_events(events)
    finally:
        runtime.close()


def blocked_process_start(config, control, metadata, guard, stopped):
    stopped.wait(60)


def test_decoder_process_start_timeout_still_bounds_waiting(source_file, monkeypatch):
    monkeypatch.setattr("app.streaming.capture_source", blocked_process_start)
    runtime, events = StreamRuntime(lambda _: []), []
    source = config(source_file, decoder_start_timeout_s=0.4)
    try:
        started = time.monotonic()
        runtime.start(source, events.append)
        wait_until(lambda: any(e.type == "error" and not e.retryable for e in events), timeout=3)
        assert events[-1].code == "CONNECT_FAILED"
        assert time.monotonic() - started < 3
        assert source.source_id not in runtime._sources
    finally:
        runtime.close()


def test_twenty_file_decoders_open_and_produce_frames(source_file):
    runtime, events = StreamRuntime(lambda _: []), []
    sources = [config(source_file) for _ in range(20)]
    try:
        for source in sources:
            runtime.start(source, events.append)
        wait_until(lambda: len({e.source_id for e in frame_events(events)}) == 20
                   or any(e.type == "error" for e in events), timeout=40)
        assert not [e for e in events if e.type == "error"]
        assert {e.source_id for e in frame_events(events)} == {s.source_id for s in sources}
        assert all(e.stats.decoded_frames > 0 for e in frame_events(events))
    finally:
        runtime.close(timeout=10)
    assert not runtime._sources
    assert not runtime._rotation
    assert not any(p.name.startswith("decoder-") for p in multiprocessing.active_children())
