import json
from pathlib import Path

IOU_THRESHOLD = 0.5
TIME_TOLERANCE_MS = 250
FPS = 30

def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0: return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / (area_a + area_b - inter)

def diagnose(pred_dir, label_dir):
    print(f"{'Видео':<30} | {'Кадр':<5} | {'Время(мс)':<10} | {'GT Эмоция':<10} | {'Pred Эмоция':<12} | {'Conf':<5} | {'IoU':<5} | {'Статус'}")
    print("-" * 120)

    for label_path in sorted(Path(label_dir).glob("*.json")):
        gt_data = json.loads(label_path.read_text(encoding="utf-8"))
        video_name = gt_data["video"]
        stem = Path(video_name).stem

        pred_path = Path(pred_dir) / f"{stem}.json"
        if not pred_path.exists():
            print(f"{video_name:<30} | НЕТ ПРЕДСКАЗАНИЯ")
            continue

        pred_data = json.loads(pred_path.read_text(encoding="utf-8"))
        pred_by_time = {f["timestamp_ms"]: f.get("faces", []) for f in pred_data.get("frames", [])}
        pred_times = sorted(pred_by_time.keys())

        for face in gt_data["faces"]:
            frame_id = face["frame_id"]
            gt_emotion = face["emotion"]
            target_time = face.get("timestamp_ms") or int((frame_id / FPS) * 1000)

            closest_time = None
            min_diff = float('inf')
            for pt in pred_times:
                diff = abs(pt - target_time)
                if diff < min_diff:
                    min_diff = diff
                    closest_time = pt

            if closest_time is None or min_diff > TIME_TOLERANCE_MS:
                print(f"{video_name:<30} | {frame_id:<5} | {target_time:<10} | {gt_emotion:<10} | -            | -     | -     | ПРОПУСК (нет времени)")
                continue

            pred_faces = pred_by_time[closest_time]
            if not pred_faces:
                print(f"{video_name:<30} | {frame_id:<5} | {target_time:<10} | {gt_emotion:<10} | -            | -     | -     | ПРОПУСК (faces=[])")
                continue

            # Находим лучшее совпадение по IoU
            best_iou = 0.0
            best_pred = None
            for p in pred_faces:
                val = iou(p["bbox"], face["bbox"])
                if val > best_iou:
                    best_iou = val
                    best_pred = p

            if best_iou < IOU_THRESHOLD:
                print(f"{video_name:<30} | {frame_id:<5} | {target_time:<10} | {gt_emotion:<10} | -            | -     | {best_iou:.2f}  | НЕ СОШЛИСЬ РАМКИ")
                continue

            pred_emotion = best_pred["emotion"]
            conf = best_pred.get("confidence", 0.0)
            is_correct = (gt_emotion == pred_emotion)
            
            status = "✅ ВЕРНО" if is_correct else "❌ ОШИБКА"
            print(f"{video_name:<30} | {frame_id:<5} | {target_time:<10} | {gt_emotion:<10} | {pred_emotion:<12} | {conf:.2f}  | {best_iou:.2f}  | {status}")

if __name__ == "__main__":
    diagnose("testdata/preds", "testdata/labels")