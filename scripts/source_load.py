"""Run a configured workload against the MVP source API and save its metrics."""

import argparse
import csv
import json
import math
import os
import sys
from datetime import UTC, datetime
from itertools import cycle, islice
from pathlib import Path
from time import monotonic, sleep
from uuid import UUID

import httpx


COUNTERS = ("decoded_frames", "selected_frames", "processed_frames", "dropped_frames", "reconnects")
CLEANUP_TIMEOUT_S = 60.0
TIMINGS = ("decode_ms", "queue_wait_ms", "detection_ms", "predict_wait_ms", "inference_ms", "preview_ms",
           "batch_wait_ms", "inference_batch_size")
COLUMNS = (
    "record_type", "started_at", "requested_sources", "requested_duration_s", "sample_interval_s",
    "base_url", "config", "profile_index", "input", "operation", "outcome", "http_status", "detail",
    "cleanup_timeout_s", "warmup_timeout_s", "elapsed_s", "source_id", "name", "kind", "state", "run_id", "stale", "error_code",
    "target_fps", "observed_fps", "result_age_ms", "sequence", "processing_latency_ms", *COUNTERS,
    "decode_time_ms", *TIMINGS,
)


class RunError(Exception):
    pass


class ApiError(RunError):
    def __init__(self, method, path, status, code):
        self.status = status
        self.code = code
        super().__init__(f"{method} {path}: HTTP {status} ({code})")


def request(client, method, path, **kwargs):
    try:
        response = client.request(method, path, **kwargs)
    except httpx.RequestError as error:
        raise RunError(f"{method} {path}: {type(error).__name__}") from None
    if not response.is_success:
        try:
            detail = response.json().get("detail")
            code = detail.get("code", "HTTP_ERROR") if isinstance(detail, dict) else "HTTP_ERROR"
        except (ValueError, AttributeError):
            code = "HTTP_ERROR"
        raise ApiError(method, path, response.status_code, code)
    return response.json() if response.content else None


def profiles(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, list) or not config:
        raise RunError("Конфигурация должна содержать непустой массив профилей.")
    for index, entry in enumerate(config, 1):
        if not isinstance(entry, dict):
            raise RunError(f"Профиль {index} должен быть объектом.")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 90:
            raise RunError(f"Профиль {index}: имя должно содержать от 1 до 90 символов.")
        kind = entry.get("kind")
        if kind == "video" and set(entry) == {"name", "kind", "file"} and isinstance(entry["file"], str):
            file = (path.parent / entry["file"]).resolve()
            if file.suffix.lower() != ".mp4":
                raise RunError(f"Профиль {index}: ожидается путь к MP4-файлу.")
            yield {"name": name, "kind": kind, "file": file, "input": entry["file"]}
        elif kind == "rtsp" and set(entry) == {"name", "kind", "url_env"} and isinstance(entry["url_env"], str):
            url = os.environ.get(entry["url_env"], "")
            yield {"name": name, "kind": kind, "url": url, "input": entry["url_env"]}
        else:
            raise RunError(f"Профиль {index}: используйте video с file или rtsp с url_env.")


OPERATION_ERRORS = (RunError, OSError, ValueError, KeyError, TypeError, AttributeError)


def error_detail(error):
    return str(error) if isinstance(error, RunError) else type(error).__name__


def create_sources(client, profiles, selected, owned, record):
    uploads = {}
    for profile, metadata in zip(profiles, selected, strict=True):
        payload = {key: metadata[key] for key in ("name", "kind")}
        operation = "create"
        try:
            if profile["kind"] == "video":
                file = profile["file"]
                if file not in uploads:
                    operation = "upload"
                    with file.open("rb") as media:
                        video = request(client, "POST", "/api/videos", files={"file": (file.name, media, "video/mp4")})
                    uploads[file] = str(UUID(video["video_id"]))
                    record(operation, metadata)
                    operation = "create"
                payload["video_id"] = uploads[file]
            else:
                payload["url"] = profile["url"]
                if not payload["url"].lower().startswith(("rtsp://", "rtsps://")):
                    raise RunError("Задайте RTSP/RTSPS URL в указанной переменной окружения.")
            source = request(client, "POST", "/api/sources", json=payload)
            source_id = str(UUID(source["source_id"]))
        except OPERATION_ERRORS as error:
            record(operation, metadata, error)
            continue
        owned[source_id] = {**metadata, "source_id": source_id}
        record(operation, owned[source_id])


def sample(source, elapsed, previous):
    source_id = source["source_id"]
    result = source["latest_result"] or {}
    row = {key: source[key] for key in ("source_id", "name", "kind", "state", "run_id", "stale", "result_age_ms")}
    row.update({key: source["stats"][key] for key in COUNTERS})
    row["decode_time_ms"] = source["stats"].get("decode_time_ms")
    row.update({key: result.get("timings", {}).get(key) for key in TIMINGS})
    before = previous.get(source_id)
    observed = None
    if before and before["run_id"] == row["run_id"] and row["run_id"] and elapsed > before["elapsed_s"]:
        delta = row["processed_frames"] - before["processed_frames"]
        if delta >= 0:
            observed = round(delta / (elapsed - before["elapsed_s"]), 3)
    row.update(
        elapsed_s=elapsed, target_fps=source["analysis_fps"], observed_fps=observed,
        error_code=(source["error"] or {}).get("code"), sequence=result.get("sequence"),
        processing_latency_ms=result.get("processing_latency_ms"),
    )
    previous[source_id] = row
    return row


def clean_up(client, owned, record, *, timeout=None):
    timeout = CLEANUP_TIMEOUT_S if timeout is None else timeout
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Время очистки должно быть конечным положительным числом.")
    pending = set(owned)
    for source_id in owned:
        try:
            response = request(client, "POST", f"/api/sources/{source_id}/stop", timeout=2)
            state = response["state"]
        except OPERATION_ERRORS as error:
            record("stop", owned[source_id], error)
            if isinstance(error, ApiError) and error.status == 404:
                pending.discard(source_id)
        else:
            record("stop", {**owned[source_id], "state": state})

    deadline = monotonic() + timeout
    while pending:
        for source_id in sorted(pending):
            current = None
            try:
                current = request(client, "GET", f"/api/sources/{source_id}", timeout=2)
                if (current["state"] == "failed"
                        and (current.get("error") or {}).get("code") == "STOP_TIMEOUT"
                        and monotonic() < deadline):
                    response = request(client, "POST", f"/api/sources/{source_id}/stop", timeout=2)
                    record("stop", {**owned[source_id], "state": response["state"]})
                request(client, "DELETE", f"/api/sources/{source_id}", timeout=2)
            except OPERATION_ERRORS as error:
                if isinstance(error, ApiError) and error.status == 404:
                    record("delete", owned[source_id])
                    pending.remove(source_id)
                    continue
                if isinstance(error, ApiError) and error.code == "SOURCE_BUSY" and monotonic() < deadline:
                    continue
                record("delete", owned[source_id], error)
                reason = (current.get("error") or {}).get("code") if current else None
                detail = f"{reason}: {error_detail(error)}" if reason else error_detail(error)
                print(f"Не удалось очистить источник {source_id}: {detail}", file=sys.stderr)
            else:
                record("delete", owned[source_id])
            pending.remove(source_id)
        if pending and monotonic() < deadline:
            sleep(min(0.25, max(0, deadline - monotonic())))


def collect_samples(client, started, duration, interval, owned, run_start, write_sample, record):
    if not started:
        return
    previous = {}
    pending_frames = set(started)
    failed_sources = set()
    start = monotonic()
    deadline = start + duration
    while True:
        now = monotonic()
        try:
            items = request(client, "GET", "/api/sources")["items"]
            by_id = {source["source_id"]: source for source in items}
        except OPERATION_ERRORS as error:
            record("list", {}, error)
        else:
            for source_id in started:
                try:
                    if source_id not in by_id:
                        raise RunError("Источник отсутствует в ответе API.")
                    row = sample(by_id[source_id], round(now - run_start, 6), previous)
                except OPERATION_ERRORS as error:
                    record("sample", owned[source_id], error)
                    continue
                write_sample(row)
                if row["processed_frames"]:
                    pending_frames.discard(source_id)
                if row["state"] == "failed" and source_id not in failed_sources:
                    failed_sources.add(source_id)
                    record("process", owned[source_id], RunError(row["error_code"] or "Состояние failed."))
        if now >= deadline:
            break
        sleep(max(0, min(now + interval, deadline) - monotonic()))

    for source_id in started:
        if source_id in pending_frames and source_id not in failed_sources:
            record("process", owned[source_id], RunError("Нет обработанных кадров."))


def warm_up(client, started, timeout, owned, record):
    pending = set(started)
    deadline = monotonic() + timeout
    while pending and monotonic() < deadline:
        try:
            items = request(client, "GET", "/api/sources")["items"]
        except OPERATION_ERRORS as error:
            record("warmup", {}, error)
            return
        for source in items:
            source_id = source["source_id"]
            if source_id not in pending:
                continue
            if source["state"] == "failed":
                record("warmup", owned[source_id], RunError((source.get("error") or {}).get("code", "failed")))
                pending.remove(source_id)
            elif source["state"] == "running" and source["stats"]["processed_frames"] > 0:
                record("warmup", owned[source_id])
                pending.remove(source_id)
        if pending:
            sleep(min(0.1, max(0, deadline - monotonic())))
    for source_id in sorted(pending):
        record("warmup", owned[source_id], RunError("Источник не выдал результат за время прогрева."))


def run(client, selected, duration, interval, output, *, config=None, cleanup_timeout=None, warmup_timeout=0):
    cleanup_timeout = CLEANUP_TIMEOUT_S if cleanup_timeout is None else cleanup_timeout
    if not math.isfinite(warmup_timeout) or warmup_timeout < 0:
        raise ValueError("Время прогрева должно быть конечным неотрицательным числом.")
    owned = {}
    started = []
    samples = []
    operations = []
    inputs = [
        {"profile_index": index, "name": f"{profile['name'].strip()} {index}", "kind": profile["kind"],
         "input": profile.get("input")}
        for index, profile in enumerate(selected, 1)
    ]
    parameters = {
        "started_at": datetime.now(UTC).isoformat(), "requested_sources": len(selected),
        "requested_duration_s": duration, "sample_interval_s": interval,
        "cleanup_timeout_s": cleanup_timeout,
        "warmup_timeout_s": warmup_timeout,
        "config": str(config) if config else None,
        "base_url": str(client.base_url.copy_with(username=None, password=None, query=None, fragment=None)),
    }
    run_start = monotonic()
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerow({"record_type": "run", **parameters})

        def record(operation, source, error=None):
            row = {
                **source, "operation": operation, "outcome": "error" if error else "ok",
                "detail": error_detail(error) if error else None,
                "error_code": error.code if isinstance(error, ApiError) else None,
                "http_status": error.status if isinstance(error, ApiError) else None,
                "elapsed_s": round(monotonic() - run_start, 6),
            }
            operations.append(row)
            writer.writerow({"record_type": "operation", **row})

        def write_sample(row):
            samples.append(row)
            writer.writerow({"record_type": "sample", **row})

        try:
            create_sources(client, selected, inputs, owned, record)
            for source_id in owned:
                try:
                    response = request(client, "POST", f"/api/sources/{source_id}/start")
                    state, run_id = response["state"], response["run_id"]
                except OPERATION_ERRORS as error:
                    record("start", owned[source_id], error)
                else:
                    started.append(source_id)
                    record("start", {**owned[source_id], "state": state, "run_id": run_id})
            if warmup_timeout:
                warm_up(client, started, warmup_timeout, owned, record)
            collect_samples(client, started, duration, interval, owned, run_start, write_sample, record)
        except KeyboardInterrupt:
            record("run", {}, RunError("Прогон прерван пользователем."))
        finally:
            clean_up(client, owned, record, timeout=cleanup_timeout)
            errors = [operation for operation in operations if operation["outcome"] == "error"]
            report = {
                **parameters, "profiles": inputs, "source_ids": list(owned), "started_source_ids": started,
                "outcome": "error" if errors else "ok", "operations": operations, "samples": samples,
            }
            (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Показатели сохранены в {output}")
    if errors:
        print(f"Операций с ошибками: {len(errors)}. Подробности в отчёте.", file=sys.stderr)
    return int(bool(errors))


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("ожидается число больше нуля")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=(1, 5, 10, 20), required=True)
    parser.add_argument("--duration", type=positive, default=60)
    parser.add_argument("--interval", type=positive, default=1)
    parser.add_argument("--cleanup-timeout", type=positive, default=CLEANUP_TIMEOUT_S,
                        help="Окно повторной остановки и удаления, по умолчанию 60 с")
    parser.add_argument("--warmup-timeout", type=positive, default=0,
                        help="Дождаться первого результата всех источников перед измерением; по умолчанию выключено")
    parser.add_argument("--output", type=Path, required=True, help="Новая папка для CSV и JSON")
    args = parser.parse_args()
    try:
        base_url = httpx.URL(args.base_url)
        if base_url.scheme not in {"http", "https"} or not base_url.host:
            raise RunError("Укажите HTTP(S) адрес API.")
        local = base_url.host in {"localhost", "127.0.0.1", "::1"}
        with httpx.Client(base_url=base_url, timeout=30, trust_env=not local) as client:
            selected = list(islice(cycle(list(profiles(args.config))), args.count))
            args.output.mkdir(parents=True)
            return run(client, selected, args.duration, args.interval, args.output, config=args.config,
                       cleanup_timeout=args.cleanup_timeout, warmup_timeout=args.warmup_timeout)
    except (RunError, OSError, ValueError, httpx.InvalidURL) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
