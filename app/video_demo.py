"""Самостоятельный запуск видеоанализа без FastAPI."""

import argparse
from pathlib import Path
from uuid import uuid4

import cv2

from app.analysis import VideoAnalyzer
from app.config import Settings
from app.media import MediaError, inspect_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Сформировать размеченное MP4 и JSON.")
    parser.add_argument("source", type=Path, help="Исходное MP4/H.264")
    parser.add_argument("output", type=Path, help="Путь для MP4. JSON сохраняется рядом.")
    args = parser.parse_args()
    output_json = args.output.with_suffix(".json")
    if args.output.suffix.lower() != ".mp4":
        parser.error("Укажите выходной файл с расширением .mp4.")
    if args.source.resolve() in {args.output.resolve(), output_json.resolve()}:
        parser.error("Исходный и выходные файлы должны различаться.")
    if args.output.exists() or output_json.exists():
        parser.error("Выходной MP4 или JSON уже существует.")
    if not args.output.parent.is_dir():
        parser.error("Укажите существующий каталог для результата.")

    settings = Settings()
    try:
        if args.source.stat().st_size > settings.max_upload_bytes:
            parser.error("Размер видео не должен превышать 100 МиБ.")
        video = inspect_video(args.source, settings)

        from app.ml import predict

        result = VideoAnalyzer(predict).analyze(
            args.source, args.output, uuid4(), video, settings.analysis_fps, lambda _: None,
        )
        try:
            output_json.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        except OSError:
            args.output.unlink(missing_ok=True)
            output_json.unlink(missing_ok=True)
            raise
    except (MediaError, OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Обработано кадров: {len(result.frames)}. Результат: {args.output}, {output_json}")


if __name__ == "__main__":
    main()
