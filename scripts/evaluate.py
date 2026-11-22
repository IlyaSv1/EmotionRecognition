#!/usr/bin/env python3
"""Оценка качества: матчинг bbox по IoU, accuracy, macro-F1, recall, FP, end-to-end.

Разметка (frame_id) сопоставляется с кадром, который система реально проанализировала:
индекс кадра предсказания = round(timestamp_ms * fps / 1000), сравнение строго по тому же кадру.
Метки на кадрах, которых система не выбирала, в метрики не входят и считаются отдельно.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

IOU_THRESHOLD = 0.5
DEFAULT_FPS = 30000 / 1001  # 29.97, реальный fps клипов UTeMo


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


def match_faces(pred_faces, gt_faces, thr=IOU_THRESHOLD):
    candidates = []
    for i, p in enumerate(pred_faces):
        for j, g in enumerate(gt_faces):
            score = iou(p['bbox'], g['bbox'])
            if score >= thr:
                candidates.append((score, i, j))
    candidates.sort(reverse=True)
    used_pred, used_gt, pairs = set(), set(), []
    for score, i, j in candidates:
        if i in used_pred or j in used_gt:
            continue
        used_pred.add(i)
        used_gt.add(j)
        pairs.append((i, j))
    unmatched_gt = [j for j in range(len(gt_faces)) if j not in used_gt]
    unmatched_pred = [i for i in range(len(pred_faces)) if i not in used_pred]
    return pairs, unmatched_gt, unmatched_pred


def macro_f1(y_true, y_pred, labels):
    f1_scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_scores.append(f1)
    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


def evaluate(pred_dir, label_dir, fps=DEFAULT_FPS):
    y_true, y_pred = [], []
    errors = []
    total_gt, total_matched, total_fp, total_off_grid = 0, 0, 0, 0
    per_video = {}

    for label_path in sorted(Path(label_dir).glob('*.json')):
        gt_data = json.loads(label_path.read_text(encoding='utf-8'))
        video_name = gt_data['video']
        video_fps = gt_data.get('fps') or fps

        pred_path = Path(pred_dir) / f'{Path(video_name).stem}.json'
        if not pred_path.exists():
            print(f'[warn] нет предсказания для {video_name}, пропуск')
            continue
        pred_data = json.loads(pred_path.read_text(encoding='utf-8'))

        # Индекс кадра, который система реально проанализировала -> лица на нём
        pred_by_frame = {
            round(f['timestamp_ms'] * video_fps / 1000): f.get('faces', [])
            for f in pred_data.get('frames', [])
        }

        gt_by_frame = defaultdict(list)
        for face in gt_data['faces']:
            gt_by_frame[face['frame_id']].append(face)

        v_gt, v_matched, v_fp, v_off = 0, 0, 0, 0
        for frame_id, gt_faces in sorted(gt_by_frame.items()):
            if frame_id not in pred_by_frame:
                v_off += len(gt_faces)
                continue
            pred_faces = pred_by_frame[frame_id]
            pairs, _, unmatched_pred = match_faces(pred_faces, gt_faces)
            v_gt += len(gt_faces)
            v_matched += len(pairs)
            v_fp += len(unmatched_pred)
            for i, j in pairs:
                true_emotion = gt_faces[j]['emotion']
                pred_emotion = pred_faces[i].get('emotion', 'unknown')
                y_true.append(true_emotion)
                y_pred.append(pred_emotion)
                if true_emotion != pred_emotion:
                    errors.append({'video': video_name, 'frame_id': frame_id, 'true': true_emotion, 'pred': pred_emotion})

        per_video[video_name] = {'gt': v_gt, 'matched': v_matched, 'fp': v_fp, 'gt_not_on_sampled_frames': v_off}
        total_gt += v_gt
        total_matched += v_matched
        total_fp += v_fp
        total_off_grid += v_off

    labels = sorted(set(y_true) | set(y_pred))
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true) if y_true else 0.0
    mf1 = macro_f1(y_true, y_pred, labels)
    detection_recall = total_matched / total_gt if total_gt else 0.0
    end_to_end = correct / total_gt if total_gt else 0.0

    return {
        'n_gt_total': total_gt + total_off_grid,
        'n_gt_on_sampled_frames': total_gt,
        'n_gt_not_on_sampled_frames': total_off_grid,
        'n_evaluated_faces': len(y_true),
        'n_correct': correct,
        'accuracy_matched': round(accuracy, 4),
        'macro_f1_matched': round(mf1, 4),
        'detection_recall': round(detection_recall, 4),
        'false_positives': total_fp,
        'end_to_end_accuracy_all_gt': round(end_to_end, 4),
        'classification_errors': errors,
        'per_video': per_video,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred-dir', required=True, help='папка с JSON предсказаний системы')
    parser.add_argument('--label-dir', required=True, help='папка с ручной разметкой')
    parser.add_argument('--fps', type=float, default=DEFAULT_FPS, help='fps исходного видео, если не задан в разметке (по умолчанию 30000/1001)')
    parser.add_argument('--out', default='testdata/eval-results.json', help='куда сохранить результат')
    args = parser.parse_args()

    results = evaluate(args.pred_dir, args.label_dir, fps=args.fps)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
