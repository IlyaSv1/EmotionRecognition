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
