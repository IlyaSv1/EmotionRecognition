"""Самостоятельная проверка runtime с MP4 и RTSP, без HTTP."""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from uuid import uuid4

from app.inference import SerializedPredict
from app.stream_types import StreamConfig
from app.streaming import StreamRuntime


@dataclass
class _Recorder:
    output: Path
    log: object
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, event):
        with self.lock:
            payload = event.model_dump(mode="json", exclude={"preview_jpeg"})
            if event.type == "frame":
                preview = self.output / f"{event.source_id}.jpg"
                preview.write_bytes(event.preview_jpeg)
            self.log.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.log.flush()


def main():
    parser = argparse.ArgumentParser(description="Проверить несколько потоков и сохранить события/JPEG.")
    parser.add_argument("sources", nargs="+", help="Пути к MP4 или RTSP URL")
    parser.add_argument("--seconds", type=float, default=10, help="Длительность проверки, по умолчанию 10 с")
    parser.add_argument("--output", type=Path, required=True, help="Новый каталог результатов")
    args = parser.parse_args()
    if not 0 < args.seconds < float("inf"):
        parser.error("--seconds должен быть конечным положительным числом.")
    configs = []
    for uri in args.sources:
        kind = "rtsp" if uri.lower().startswith(("rtsp://", "rtsps://")) else "video"
        if kind == "video":
            path = Path(uri)
            if not path.is_file():
                parser.error("Локальный видеофайл не найден.")
            uri = str(path.resolve())
        configs.append(StreamConfig(source_id=uuid4(), run_id=uuid4(), kind=kind, uri=uri))
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except OSError:
        parser.error("Укажите новый доступный каталог для результатов.")

    with (args.output / "events.jsonl").open("w", encoding="utf-8") as log:
        recorder = _Recorder(args.output, log)
        runtime = StreamRuntime(SerializedPredict())
        try:
            for config in configs:
                runtime.start(config, recorder)
                print(f"Источник {config.source_id} ({config.kind})")
            time.sleep(args.seconds)
        except KeyboardInterrupt:
            pass
        finally:
            runtime.close()
    print(f"События и последние JPEG сохранены в {args.output}")


if __name__ == "__main__":
    main()
