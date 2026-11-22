import json
import sys
from pathlib import Path

IOU_THRESHOLD = 0.5
DEFAULT_FPS = 30000 / 1001  # реальный fps клипов UTeMo


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / (area_a + area_b - inter)


def diagnose(pred_dir, label_dir):
    print(f"{'Видео':<30} | {'Кадр':<5} | {'GT Эмоция':<10} | {'Pred Эмоция':<12} | {'Conf':<5} | {'IoU':<5} | Статус")
    print('-' * 110)

    for label_path in sorted(Path(label_dir).glob('*.json')):
        gt_data = json.loads(label_path.read_text(encoding='utf-8'))
        video_name = gt_data['video']
        fps = gt_data.get('fps') or DEFAULT_FPS

        pred_path = Path(pred_dir) / f'{Path(video_name).stem}.json'
        if not pred_path.exists():
            print(f'{video_name:<30} | НЕТ ПРЕДСКАЗАНИЯ')
            continue

        pred_data = json.loads(pred_path.read_text(encoding='utf-8'))
        pred_by_frame = {
            round(f['timestamp_ms'] * fps / 1000): f.get('faces', [])
            for f in pred_data.get('frames', [])
        }

        for face in gt_data['faces']:
            frame_id = face['frame_id']
            gt_emotion = face['emotion']

            if frame_id not in pred_by_frame:
                print(f'{video_name:<30} | {frame_id:<5} | {gt_emotion:<10} | -            | -     | -     | ВНЕ КАДРОВ СИСТЕМЫ')
                continue

            pred_faces = pred_by_frame[frame_id]
            if not pred_faces:
                print(f'{video_name:<30} | {frame_id:<5} | {gt_emotion:<10} | -            | -     | -     | ПРОПУСК (faces=[])')
                continue

            best_iou, best_pred = 0.0, None
            for p in pred_faces:
                val = iou(p['bbox'], face['bbox'])
                if val > best_iou:
                    best_iou, best_pred = val, p

            if best_pred is None or best_iou < IOU_THRESHOLD:
                print(f'{video_name:<30} | {frame_id:<5} | {gt_emotion:<10} | -            | -     | {best_iou:.2f}  | НЕ СОШЛИСЬ РАМКИ')
                continue

            pred_emotion = best_pred['emotion']
            conf = best_pred.get('confidence', 0.0)
            status = 'ВЕРНО' if gt_emotion == pred_emotion else 'ОШИБКА'
            print(f'{video_name:<30} | {frame_id:<5} | {gt_emotion:<10} | {pred_emotion:<12} | {conf:.2f}  | {best_iou:.2f}  | {status}')


if __name__ == '__main__':
    reconfigure = getattr(sys.stdout, 'reconfigure', None)
    if reconfigure is not None:
        reconfigure(encoding='utf-8')
    diagnose('testdata/preds', 'testdata/labels')
