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
COLUMNS = (
    "elapsed_s", "source_id", "name", "kind", "state", "run_id", "stale", "error_code",
    "target_fps", "observed_fps", "result_age_ms", "sequence", "processing_latency_ms", *COUNTERS,
)


class RunError(Exception):
    pass


class ApiError(RunError):
    def __init__(self, method, path, status, code):
        self.status = status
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
            if not file.is_file() or file.suffix.lower() != ".mp4":
                raise RunError(f"Профиль {index}: ожидается существующий MP4-файл.")
            yield {"name": name, "kind": kind, "file": file}
        elif kind == "rtsp" and set(entry) == {"name", "kind", "url_env"} and isinstance(entry["url_env"], str):
            url = os.environ.get(entry["url_env"], "")
            if not url.lower().startswith(("rtsp://", "rtsps://")):
                raise RunError(f"Профиль {index}: задайте RTSP/RTSPS URL в указанной переменной окружения.")
            yield {"name": name, "kind": kind, "url": url}
        else:
            raise RunError(f"Профиль {index}: используйте video с file или rtsp с url_env.")


def create_sources(client, selected, owned):
    uploads = {}
    for index, profile in enumerate(selected, 1):
        name = f"{profile['name'].strip()} {index}"
        payload = {"name": name, "kind": profile["kind"]}
        if profile["kind"] == "video":
            file = profile["file"]
            if file not in uploads:
                with file.open("rb") as media:
                    video = request(client, "POST", "/api/videos", files={"file": (file.name, media, "video/mp4")})
                uploads[file] = video["video_id"]
            payload["video_id"] = uploads[file]
        else:
            payload["url"] = profile["url"]
        source = request(client, "POST", "/api/sources", json=payload)
        owned.append(str(UUID(source["source_id"])))


def sample(client, source_ids, elapsed, previous):
    items = request(client, "GET", "/api/sources")["items"]
    by_id = {source["source_id"]: source for source in items}
    for source_id in source_ids:
        source = by_id.get(source_id)
        if source is None:
            raise RunError(f"Источник {source_id} исчез во время прогона.")
        result = source["latest_result"] or {}
        row = {key: source[key] for key in ("source_id", "name", "kind", "state", "run_id", "stale", "result_age_ms")}
        row.update({key: source["stats"][key] for key in COUNTERS})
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
        yield row


def clean_up(client, owned):
    problems = []
    pending = set(owned)
    for source_id in owned:
        try:
            request(client, "POST", f"/api/sources/{source_id}/stop", timeout=2)
        except ApiError as error:
            if error.status == 404:
                pending.discard(source_id)
        except RunError:
            pass  # DELETE below determines whether the source is still present.

    deadline = monotonic() + 15
    while pending:
        for source_id in sorted(pending):
            try:
                request(client, "DELETE", f"/api/sources/{source_id}", timeout=2)
            except ApiError as error:
                if error.status == 409:
                    continue
                if error.status != 404:
                    problems.append(str(error))
            except RunError as error:
                problems.append(str(error))
            pending.remove(source_id)
        if not pending or monotonic() >= deadline:
            break
        sleep(0.25)
    problems.extend(f"Источник {source_id} остался в реестре после попытки остановки." for source_id in sorted(pending))
    return problems


def run(client, selected, duration, interval, output):
    owned = []
    samples = []
    previous = {}
    failure = None
    started_at = datetime.now(UTC).isoformat()
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        try:
            create_sources(client, selected, owned)
            for source_id in owned:
                request(client, "POST", f"/api/sources/{source_id}/start")
            start = monotonic()
            deadline = start + duration
            pending_frames = set(owned)
            failed_sources = set()
            while True:
                now = monotonic()
                rows = list(sample(client, owned, round(now - start, 6), previous))
                samples.extend(rows)
                writer.writerows(rows)
                file.flush()
                for row in rows:
                    if row["processed_frames"]:
                        pending_frames.discard(row["source_id"])
                    if row["state"] == "failed":
                        failed_sources.add(row["source_id"])
                if now >= deadline:
                    break
                sleep(max(0, min(now + interval, deadline) - monotonic()))
            if pending_frames or failed_sources:
                failure = f"Без обработанных кадров: {len(pending_frames)}; с состоянием failed: {len(failed_sources)}."
        except KeyboardInterrupt:
            failure = "Прогон прерван пользователем."
        except (RunError, OSError, ValueError, KeyError, TypeError) as error:
            failure = str(error) if isinstance(error, RunError) else f"Ошибка чтения профиля или ответа: {type(error).__name__}."
        finally:
            cleanup_errors = clean_up(client, owned)
            report = {
                "started_at": started_at, "requested_sources": len(selected), "source_ids": owned,
                "requested_duration_s": duration, "sample_interval_s": interval,
                "failure": failure, "cleanup_errors": cleanup_errors, "samples": samples,
            }
            (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Показатели сохранены в {output}")
    for problem in ([failure] if failure else []) + cleanup_errors:
        print(problem, file=sys.stderr)
    return 1 if failure or cleanup_errors else 0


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
    parser.add_argument("--output", type=Path, required=True, help="Новая папка для CSV и JSON")
    args = parser.parse_args()
    try:
        with httpx.Client(base_url=args.base_url, timeout=30) as client:
            if client.base_url.scheme not in {"http", "https"} or not client.base_url.host:
                raise RunError("Укажите HTTP(S) адрес API.")
            selected = list(islice(cycle(list(profiles(args.config))), args.count))
            args.output.mkdir(parents=True)
            return run(client, selected, args.duration, args.interval, args.output)
    except (RunError, OSError, ValueError, httpx.InvalidURL) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
