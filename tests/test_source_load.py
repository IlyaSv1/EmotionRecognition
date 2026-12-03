import csv
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.analysis import StubAnalyzer
from app.config import Settings
from app.main import create_app
from app.sources import SourceService, SourceServiceError
from scripts.source_load import profiles, request, run
from test_sources import FakeRuntime, frame


class SamplingRuntime(FakeRuntime):
    def start(self, config, emit):
        super().start(config, emit)
        emit(frame(config, sequence=1, faces=[{"bbox": [1, 1, 20, 20], "emotion": "happy", "confidence": 0.8}]))


@pytest.mark.parametrize("count", [1, 5, 10, 20])
def test_load_sizes_export_and_clean_up(tmp_path, count):
    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), runtime_factory=SamplingRuntime)
    profile = {"name": "Камера", "kind": "rtsp", "url": "rtsp://user:secret@localhost/camera"}
    with TestClient(app) as client:
        existing = []
        if count < 20:
            source = request(client, "POST", "/api/sources", json=profile)
            existing.append(source["source_id"])
        assert run(client, [profile] * count, 0.02, 0.01, tmp_path) == 0
        remaining = request(client, "GET", "/api/sources")["items"]
        assert [source["source_id"] for source in remaining] == existing

    report = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    with (tmp_path / "metrics.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    sample_rows = [row for row in rows if row["record_type"] == "sample"]
    assert len(report["source_ids"]) == count
    assert len(report["samples"]) == len(sample_rows)
    assert sample_rows[0]["observed_fps"] == ""
    assert rows[0]["requested_sources"] == str(count)
    assert len(report["operations"]) == count * 4
    assert any(row["observed_fps"] is not None for row in report["samples"])
    assert all(row["processing_latency_ms"] == 50 for row in report["samples"])
    assert "secret" not in str(report)


def test_run_cleans_up_when_runtime_is_missing(tmp_path):
    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), runtime_factory=lambda _: None)
    config = Path(__file__).resolve().parents[1] / "docs/examples/mvp/load-config.json"
    selected = list(profiles(config))
    with TestClient(app) as client:
        assert run(client, selected[:-1], 0.01, 0.01, tmp_path) == 1
        assert request(client, "GET", "/api/sources") == {"items": []}

    report = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    errors = [entry for entry in report["operations"] if entry["outcome"] == "error"]
    assert [(entry["operation"], entry["error_code"]) for entry in errors] == [("start", "RUNTIME_NOT_AVAILABLE")]


def test_partial_failure_records_affected_sources_and_continues(tmp_path, monkeypatch):
    original_start = SourceService.start

    async def start(service, source_id):
        if service.get(source_id).name == "Камера 3":
            raise SourceServiceError(503, "START_REJECTED", "Тестовый отказ запуска.")
        return await original_start(service, source_id)

    monkeypatch.setattr(SourceService, "start", start)
    profile = {"name": "Камера", "kind": "rtsp", "url": "rtsp://localhost/camera"}
    missing = {"name": "Файл", "kind": "video", "file": tmp_path / "missing.mp4", "input": "missing.mp4"}
    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), runtime_factory=SamplingRuntime)
    with TestClient(app) as client:
        existing = request(client, "POST", "/api/sources", json=profile)
        assert run(client, [profile, missing, profile, profile, profile], 0.02, 0.01, tmp_path) == 1
        assert request(client, "GET", "/api/sources")["items"] == [existing]

    report = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    errors = [row for row in report["operations"] if row["outcome"] == "error"]
    assert [(row["operation"], row["profile_index"]) for row in errors] == [("upload", 2), ("start", 3)]
    assert errors[1]["source_id"] in report["source_ids"]
    assert len(report["source_ids"]) == 4
    assert {row["name"] for row in report["samples"]} == {"Камера 1", "Камера 4", "Камера 5"}
    with (tmp_path / "metrics.csv").open(encoding="utf-8", newline="") as file:
        errors_csv = [row for row in csv.DictReader(file) if row["outcome"] == "error"]
    assert [(row["operation"], row["profile_index"]) for row in errors_csv] == [("upload", "2"), ("start", "3")]


class StopTimeoutOnceRuntime(FakeRuntime):
    def stop(self, source_id, run_id, timeout=10.0):
        self.stops.append((source_id, run_id))
        if len(self.stops) == 1:
            raise TimeoutError("Первый вызов ML ещё не завершился.")


def test_cleanup_retries_stop_timeout_and_preserves_other_sources(tmp_path):
    from scripts.source_load import clean_up

    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), runtime_factory=StopTimeoutOnceRuntime)
    profile = {"name": "Источник", "kind": "rtsp", "url": "rtsp://localhost/camera"}
    recorded = []
    with TestClient(app) as client:
        foreign = request(client, "POST", "/api/sources", json=profile)
        owned = request(client, "POST", "/api/sources", json=profile)
        source_id = owned["source_id"]
        request(client, "POST", f"/api/sources/{source_id}/start")
        clean_up(client, {source_id: {"source_id": source_id}},
                 lambda operation, source, error=None: recorded.append((operation, source, error)))
        assert [source["source_id"] for source in request(client, "GET", "/api/sources")["items"]] == [foreign["source_id"]]
        assert len(app.state.sources.runtime.stops) == 2
        assert [operation for operation, _, error in recorded if error is None] == ["stop", "stop", "delete"]
        assert not [error for _, _, error in recorded if error is not None]


class StopAlwaysTimesOutRuntime(FakeRuntime):
    def stop(self, source_id, run_id, timeout=10.0):
        self.stops.append((source_id, run_id))
        raise TimeoutError("Остановка ещё не подтверждена.")


def test_cleanup_timeout_reports_unfinished_source_id_and_reason(tmp_path, monkeypatch, capsys):
    import time
    from scripts.source_load import clean_up

    monkeypatch.setattr("scripts.source_load.CLEANUP_TIMEOUT_S", 0.3)
    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), runtime_factory=StopAlwaysTimesOutRuntime)
    recorded = []
    with TestClient(app) as client:
        owned = request(client, "POST", "/api/sources",
                        json={"name": "Зависший", "kind": "rtsp", "url": "rtsp://user:secret@localhost/camera"})
        source_id = owned["source_id"]
        request(client, "POST", f"/api/sources/{source_id}/start")
        started = time.monotonic()
        clean_up(client, {source_id: {"source_id": source_id}},
                 lambda operation, source, error=None: recorded.append((operation, source, error)))
        assert time.monotonic() - started < 2
        assert request(client, "GET", f"/api/sources/{source_id}")["state"] == "failed"
        failed = [(operation, source, error) for operation, source, error in recorded if error is not None]
        assert len(failed) == 1
        assert failed[0][0] == "delete"
        assert failed[0][1]["source_id"] == source_id
        assert failed[0][2].code == "SOURCE_BUSY"
        stderr = capsys.readouterr().err
        assert source_id in stderr
        assert "STOP_TIMEOUT" in stderr
        assert "secret" not in stderr


class SlowCompletingRuntime(FakeRuntime):
    def stop(self, source_id, run_id, timeout=10.0):
        import time
        self.stops.append((source_id, run_id))
        if not hasattr(self, 'ready_at'):
            self.ready_at = time.monotonic() + 0.5
        if time.monotonic() < self.ready_at:
            time.sleep(min(timeout, self.ready_at - time.monotonic()))
        if time.monotonic() < self.ready_at:
            raise TimeoutError('Вызов ML ещё выполняется.')


def test_custom_cleanup_budget_waits_past_old_window_and_preserves_other_source(tmp_path, monkeypatch):
    from scripts.source_load import clean_up

    monkeypatch.setattr('scripts.source_load.CLEANUP_TIMEOUT_S', 0.15)
    app = create_app(Settings(storage_dir=tmp_path, source_stop_timeout_s=0.05),
                     StubAnalyzer(), runtime_factory=SlowCompletingRuntime)
    profile = {'name':'Источник', 'kind':'rtsp', 'url':'rtsp://localhost/camera'}
    recorded = []
    with TestClient(app) as client:
        foreign = request(client, 'POST', '/api/sources', json=profile)
        owned = request(client, 'POST', '/api/sources', json=profile)
        source_id = owned['source_id']
        request(client, 'POST', f'/api/sources/{source_id}/start')
        clean_up(client, {source_id: {'source_id':source_id}},
                 lambda op, src, error=None: recorded.append((op, src, error)), timeout=2)
        assert request(client, 'GET', '/api/sources')['items'] == [foreign]
        assert len(app.state.sources.runtime.stops) >= 2
        assert not [error for _, _, error in recorded if error is not None]
        assert recorded[-1][0] == 'delete'


def test_cli_export_preserves_stage_timings_and_cleanup_budget(tmp_path):
    from app.stream_types import FrameTimings

    class TimedRuntime(FakeRuntime):
        def start(self, config, emit):
            super().start(config, emit)
            event = frame(config)
            emit(event.model_copy(update={'timings': FrameTimings(
                decode_ms=1, queue_wait_ms=2, detection_ms=3, predict_wait_ms=4, inference_ms=35, preview_ms=6)}))

    app = create_app(Settings(storage_dir=tmp_path), StubAnalyzer(), runtime_factory=TimedRuntime)
    profile = {'name':'Источник', 'kind':'rtsp', 'url':'rtsp://localhost/camera'}
    with TestClient(app) as client:
        assert run(client, [profile], 0.02, 0.01, tmp_path, cleanup_timeout=7) == 0
    report = json.loads((tmp_path/'metrics.json').read_text(encoding='utf-8'))
    rows = list(csv.DictReader((tmp_path/'metrics.csv').open(encoding='utf-8', newline='')))
    assert report['cleanup_timeout_s'] == 7
    row = report['samples'][-1]
    assert row['predict_wait_ms'] == 4 and row['inference_ms'] == 35
    exported = [r for r in rows if r['record_type']=='sample'][-1]
    assert float(exported['inference_ms']) == 35
    assert float(exported['decode_ms']) == 1


def test_warmup_only_waits_for_owned_started_sources_and_is_exported(tmp_path):
    app=create_app(Settings(storage_dir=tmp_path),StubAnalyzer(),runtime_factory=SamplingRuntime)
    profile={'name':'Источник','kind':'rtsp','url':'rtsp://localhost/camera'}
    with TestClient(app) as client:
        foreign=request(client,'POST','/api/sources',json=profile)
        assert run(client,[profile],.02,.01,tmp_path,warmup_timeout=1)==0
        assert request(client,'GET','/api/sources')['items']==[foreign]
    report=json.loads((tmp_path/'metrics.json').read_text(encoding='utf-8'))
    assert report['warmup_timeout_s']==1
    warm=[op for op in report['operations'] if op['operation']=='warmup']
    assert len(warm)==1 and warm[0]['outcome']=='ok'
    assert warm[0]['source_id']!=foreign['source_id']
    assert report['samples'][0]['elapsed_s']>=warm[0]['elapsed_s']


def test_warmup_timeout_is_reported_and_owned_sources_are_still_cleaned(tmp_path):
    app=create_app(Settings(storage_dir=tmp_path),StubAnalyzer(),runtime_factory=FakeRuntime)
    profile={'name':'Источник','kind':'rtsp','url':'rtsp://localhost/camera'}
    with TestClient(app) as client:
        assert run(client,[profile],.02,.01,tmp_path,warmup_timeout=.05)==1
        assert request(client,'GET','/api/sources')['items']==[]
    report=json.loads((tmp_path/'metrics.json').read_text(encoding='utf-8'))
    warm=[op for op in report['operations'] if op['operation']=='warmup']
    assert len(warm)==1 and warm[0]['outcome']=='error'
    assert any(op['operation']=='delete' and op['outcome']=='ok' for op in report['operations'])
