#!/usr/bin/env python3
"""Сверка размеченных кадров с кадрами, фактически выбранными системой.

Для каждого клипа вызывает app.video.sample_frames (тот же выбор кадров, что и при анализе),
определяет реальный fps видео и показывает, какой выбранный системой кадр ближе всего
к каждому размеченному frame_id и совпадает ли он с размеченным кадром.
С --dump-dir сохраняет выбранные системой кадры в JPEG для перепроверки разметки.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.video import sample_frames  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description='Сверка разметки с кадрами, выбранными системой.')
    parser.add_argument('--label-dir', default='testdata/labels', help='папка с ручной разметкой')
    parser.add_argument('--video-dir', default='testdata/raw/utemo', help='папка с исходными видео')
    parser.add_argument('--analysis-fps', type=int, default=2, help='частота анализа системы')
    parser.add_argument('--dump-dir', default=None, help='куда сохранить кадры, выбранные системой')
    args = parser.parse_args()

    reconfigure = getattr(sys.stdout, 'reconfigure', None)
    if reconfigure is not None:
        reconfigure(encoding='utf-8')

    print(f"{'Видео':<32} | {'fps':<6} | {'frame_id':<8} | {'Разметка, мс':<12} | {'Кадр системы, мс':<16} | {'Индекс кадра':<12} | {'Разница':<8} | Тот же кадр")
    print('-' * 130)

    for label_path in sorted(Path(args.label_dir).glob('*.json')):
        gt = json.loads(label_path.read_text(encoding='utf-8'))
        video_path = Path(args.video_dir) / gt['video']
        if not video_path.exists():
            print(f"{gt['video']:<32} | видео не найдено: {video_path}")
            continue

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        selected = {}
        for timestamp_ms, frame in sample_frames(video_path, args.analysis_fps):
            selected[timestamp_ms] = round(timestamp_ms * fps / 1000)
            if args.dump_dir:
                out_dir = Path(args.dump_dir) / video_path.stem
                out_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_dir / f'ts{timestamp_ms:05d}_f{selected[timestamp_ms]:04d}.jpg'), frame)

        for face in gt['faces']:
            frame_id = face['frame_id']
            label_ms = frame_id / fps * 1000
            nearest_ts = min(selected, key=lambda t: abs(t - label_ms))
            nearest_idx = selected[nearest_ts]
            delta = nearest_idx - frame_id
            same = 'да' if delta == 0 else 'НЕТ'
            print(f"{gt['video']:<32} | {fps:<6.2f} | {frame_id:<8} | {label_ms:<12.0f} | {nearest_ts:<16} | {nearest_idx:<12} | {delta:<8} | {same}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
