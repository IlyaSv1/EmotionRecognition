import csv
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.analysis import StubAnalyzer
from app.config import Settings
from app.main import create_app
from scripts.source_load import profiles, request, run
from test_sources import FakeRuntime, frame


class SamplingRuntime(FakeRuntime):
    def start(self, config, emit):
        super().start(config, emit)
        emit(frame(config, sequence=1))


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
    assert len(report["source_ids"]) == count
    assert len(report["samples"]) == len(rows)
    assert rows[0]["observed_fps"] == ""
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
    assert "RUNTIME_NOT_AVAILABLE" in report["failure"]
    assert report["cleanup_errors"] == []
