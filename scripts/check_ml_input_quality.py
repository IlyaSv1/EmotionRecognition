"""Fixed-crop JPEG robustness check on existing labelled UTeMo frames.
Run from repository root: python -m scripts.check_ml_input_quality --help
Not an independent test of model generalization or detector robustness.
"""
import argparse
import hashlib
import json
import math
import os
import platform
from collections import Counter, defaultdict
from pathlib import Path

from scripts.evaluate import CLASSES, DEFAULT_FPS, macro_f1, match_faces


QUALITIES = (None, 75, 50, 25)


def jpeg_roundtrip(crop, quality):
    import cv2
    if quality is None:
        return crop
    ok, encoded = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError('JPEG encode failed')
    result = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if result is None or result.shape != crop.shape or result.dtype != crop.dtype:
        raise RuntimeError('JPEG decode failed or image shape changed')
    return result


def collect(video_dir, label_dir, analysis_fps):
    from app.video import FaceDetector, sample_frames
    paths = sorted(p for p in label_dir.glob('*.json') if not p.name.startswith('_'))
    if not paths:
        raise ValueError('No label files')
    detector = FaceDetector()
    samples, videos = [], []
    seen = set()
    for path in paths:
        gt = json.loads(path.read_text(encoding='utf-8'))
        name = gt['video']
        if name in seen or Path(name).name != name:
            raise ValueError(f'Duplicate or invalid video name: {name}')
        seen.add(name)
        video = video_dir / name
        if not video.is_file():
            raise FileNotFoundError(video)
        fps = gt.get('fps') or DEFAULT_FPS
        by_frame = defaultdict(list)
        for face in gt['faces']:
            if face['emotion'] not in CLASSES:
                raise ValueError(f'Unexpected label: {face}')
            by_frame[face['frame_id']].append(face)
        sampled = set()
        matched = 0
        for timestamp, frame in sample_frames(video, analysis_fps):
            frame_id = round(timestamp * fps / 1000)
            if frame_id in sampled:
                raise ValueError(f'Duplicate frame index: {name}, {frame_id}')
            sampled.add(frame_id)
            if frame_id not in by_frame:
                continue
            detected = detector.detect(frame)
            pairs, _, _ = match_faces([{'bbox': box} for box, _ in detected], by_frame[frame_id])
            for i, j in sorted(pairs):
                box, crop = detected[i]
                row = {'video': name, 'frame_id': frame_id, 'timestamp_ms': timestamp,
                       'gt_index': j, 'bbox': list(box), 'true': by_frame[frame_id][j]['emotion'],
                       'crop_sha256': hashlib.sha256(crop.tobytes()).hexdigest(),
                       'crop_shape': list(crop.shape)}
                samples.append((row, crop))
                matched += 1
        n_gt = sum(map(len, by_frame.values()))
        n_sampled = sum(len(faces) for idx, faces in by_frame.items() if idx in sampled)
        with video.open('rb') as stream:
            video_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        videos.append({'video': name, 'video_sha256': video_hash,
                       'label_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'n_gt': n_gt, 'n_sampled_gt': n_sampled, 'n_matched': matched})
        print(f'{name}: {matched}/{n_sampled} matched', flush=True)
    if not samples:
        raise RuntimeError('No matched faces')
    return samples, videos


def metrics(rows, clean):
    true = [r['true'] for r in rows]
    pred = [r['pred'] for r in rows]
    n = len(rows)
    correct = sum(t == p for t, p in zip(true, pred, strict=True))
    counts = Counter(zip(true, pred, strict=True))
    return {'n_matched': n, 'n_correct': correct, 'accuracy_matched': correct / n,
            'macro_f1_all7_matched': macro_f1(true, pred, CLASSES),
            'macro_f1_union_matched': macro_f1(true, pred, sorted(set(true) | set(pred))),
            'changed_vs_clean': sum(p != c['pred'] for p, c in zip(pred, clean, strict=True)),
            'support_gt_by_class': {c: true.count(c) for c in CLASSES},
            'confusion_labels': list(CLASSES),
            'confusion_matrix_matched': [[counts[t, p] for p in CLASSES] for t in CLASSES]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('original', 'v35'), required=True)
    parser.add_argument('--video-dir', type=Path, required=True)
    parser.add_argument('--label-dir', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1 or args.out.exists():
        parser.error('Use positive threads and a new output path')
    if not args.video_dir.is_dir() or not args.label_dir.is_dir():
        parser.error('Video and label directories must exist')
    os.environ.pop('EMOTION_ML_V33_WEIGHTS', None)
    os.environ.pop('EMOTION_ML_V35', None)
    os.environ.pop('EMOTION_ML_AN36_HEAD', None)
    os.environ.pop('EMOTION_ML_AN36_PAIR', None)
    if args.mode == 'v35':
        if args.weights is None or not args.weights.is_file():
            parser.error('V35 requires --weights')
        os.environ['EMOTION_ML_V33_WEIGHTS'] = str(args.weights.resolve())
        os.environ['EMOTION_ML_V35'] = '1'
    import cv2
    import torch
    from app.config import Settings
    from app.ml import predict
    torch.set_num_threads(args.threads)
    analysis_fps = Settings().analysis_fps
    samples, videos = collect(args.video_dir, args.label_dir, analysis_fps)
    metadata = [row for row, _ in samples]
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    report = {'mode': args.mode, 'platform': platform.platform(), 'python': platform.python_version(),
              'torch': torch.__version__, 'torch_threads': torch.get_num_threads(),
              'opencv': cv2.__version__, 'analysis_fps': analysis_fps,
              'classifier_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest() if args.mode == 'v35' else None,
              'protocol': 'JPEG encode/decode of fixed detected BGR crops; no re-detection or model tuning; existing development-overlapping labels; clean means no additional JPEG compression',
              'input_sha256': digest, 'videos': videos, 'samples': metadata, 'conditions': {}}
    clean = None
    for quality in QUALITIES:
        key = 'clean' if quality is None else f'jpeg_{quality}'
        rows = []
        image_hash = hashlib.sha256()
        for row, crop in samples:
            image = jpeg_roundtrip(crop, quality)
            image_hash.update(image.tobytes())
            result = predict([image])
            if len(result) != 1:
                raise RuntimeError('Unexpected prediction count')
            pred, confidence = result[0]['emotion'], float(result[0]['confidence'])
            if pred not in CLASSES or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise RuntimeError('Invalid prediction')
            rows.append({'true': row['true'], 'pred': pred, 'confidence': confidence})
        if clean is None:
            clean = rows
        m = metrics(rows, clean)
        report['conditions'][key] = {'metrics': m, 'image_sha256': image_hash.hexdigest(), 'predictions': rows}
        print(f'{args.mode} {key}: {m["n_correct"]}/{m["n_matched"]}, F1(all7)={m["macro_f1_all7_matched"]:.4f}, changed={m["changed_vs_clean"]}', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(f'Report: {args.out}', flush=True)


if __name__ == '__main__':
    main()
