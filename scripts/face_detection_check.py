"""Issue #51: baseline YuNet detection at original size and max_side=640.
Run from project root: python -m scripts.face_detection_check --output .runtime/issue51-baseline
This does not run the emotion model or change production detector settings.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time
import zipfile

import cv2
import numpy as np
from app.video import FaceDetector, sample_frames
from scripts.evaluate import match_faces

ROOT = Path(__file__).resolve().parents[1]
MODES = (0, 640)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def head():
    try:
        top = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        if Path(top).resolve() == ROOT:
            return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def detect(detectors, image, repeats, reverse):
    result = {}
    for side in reversed(MODES) if reverse else MODES:
        times, previous = [], None
        for _ in range(repeats):
            started = time.perf_counter_ns()
            boxes = [list(box) for box, _ in detectors[side].detect(image)]
            times.append((time.perf_counter_ns() - started) / 1e6)
            if previous is not None and boxes != previous:
                raise RuntimeError('Non-deterministic detector output on an unchanged frame')
            previous = boxes
        result[str(side)] = dict(boxes=boxes, count=len(boxes), detection_ms=times)
    return result


def preview(path, image, row, truth=()):
    panels = []
    for side in MODES:
        canvas = image.copy()
        for face in truth:
            x1, y1, x2, y2 = face['bbox']
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 180, 255), 3)
        for x1, y1, x2, y2 in row[str(side)]['boxes']:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 230, 40), 3)
        canvas = cv2.resize(canvas, (640, round(image.shape[0] * 640 / image.shape[1])))
        text = f'size={side or "original"}, faces={row[str(side)]["count"]}'
        cv2.putText(canvas, text, (10, 25), 0, .6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (10, 25), 0, .6, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(canvas)
    ok, encoded = cv2.imencode('.jpg', np.concatenate(panels, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError('Cannot encode preview')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def compare_baseline(out, baseline):
    before = json.loads((baseline / 'summary.json').read_text(encoding='utf-8'))
    after = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    old_env = json.loads((baseline / 'environment.json').read_text(encoding='utf-8'))
    new_env = json.loads((out / 'environment.json').read_text(encoding='utf-8'))
    for key in ('inputs', 'labels', 'model_sha256', 'sample_fps', 'modes'):
        if old_env[key] != new_env[key]:
            raise ValueError('Baseline is not comparable: ' + key)
    old_rows = {r['video']: r for r in before['per_video']}
    pairs = []
    for row in after['per_video']:
        prev = old_rows[row['video']]
        if prev['frames'] != row['frames']:
            raise ValueError('Baseline sampled frame count differs')
        for side in ('0', '640'):
            pairs.append(dict(video=row['video'], mode=side, frames=row['frames'],
                detections_before=prev[side]['detections'], detections_after=row[side]['detections'],
                empty_before=prev[side]['empty_frames'], empty_after=row[side]['empty_frames'],
                median_ms_before=prev[side]['median_ms'], median_ms_after=row[side]['median_ms']))
    save(out / 'comparison.json', dict(threshold_before=old_env['score_threshold'], threshold_after=new_env['score_threshold'],
         gt_before=before['labelled_detection'], gt_after=after['labelled_detection'], per_video=pairs,
         timing_environment_same=all(old_env[k] == new_env[k] for k in ('opencv', 'opencv_threads', 'platform', 'repeats')),
         warning='Sequential measurements; differences can include load/noise. More detections alone do not prove accuracy.'))
    save(out / 'baseline-environment.json', old_env)
    save(out / 'baseline-summary.json', before)


def run(args):
    out = args.output.resolve()
    archive = out.with_name(out.name + '-results.zip')
    if out.exists() or archive.exists():
        raise ValueError('Output exists; choose a fresh directory')
    out.mkdir(parents=True)
    videos = sorted((ROOT / 'testdata/raw/mixkit').glob('*.mp4')) + sorted((ROOT / 'testdata/raw/utemo').glob('*.mp4'))
    labels = {}
    for p in (ROOT / 'testdata/labels').glob('*.json'):
        if not p.name.startswith('_'):
            data = json.loads(p.read_text(encoding='utf-8'))
            labels[data['video']] = data
    if not videos or not labels:
        raise RuntimeError('Missing video set or labels')
    required = set(labels) | {'mixkit_happy_couple_008.mp4', 'mixkit_happy_couple_009.mp4', 'mixkit_dark_neutral_003.mp4', 'mixkit_dark_neutral_004.mp4', 'mixkit_no_people_015.mp4', 'mixkit_no_people_016.mp4'}
    missing = required - {p.name for p in videos}
    if missing:
        raise RuntimeError('Missing required clips: ' + ', '.join(sorted(missing)))
    threshold = FaceDetector(score_threshold=args.threshold).score_threshold
    save(out / 'environment.json', dict(project_head=head(), python=platform.python_version(),
         platform=platform.platform(), opencv=cv2.__version__, opencv_threads=cv2.getNumThreads(),
         source_sha256=sha(ROOT / 'app/video.py'), helper_sha256=sha(Path(__file__)), model_sha256=sha(ROOT / 'app/models/face_detection_yunet_2023mar.onnx'),
         score_threshold=threshold, modes=list(MODES), sample_fps=2, repeats=args.repeats,
         labels=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sorted((ROOT / 'testdata/labels').glob('*.json')) if not p.name.startswith('_')],
         inputs=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in videos]))
    rows, annotated, per_video = [], [], []
    for number, video in enumerate(videos, 1):
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():
                raise RuntimeError('Cannot open ' + video.name)
            fps = cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()
        detectors = {side: FaceDetector(side, score_threshold=threshold) for side in MODES}
        local, difference_saved = [], False
        for index, (timestamp, image) in enumerate(sample_frames(video, 2)):
            if index == 0:
                for detector in detectors.values():
                    detector.detect(image)  # excluded warmup before timing
            row = dict(video=video.name, frame_id=round(timestamp * fps / 1000), timestamp_ms=timestamp,
                       width=image.shape[1], height=image.shape[0], **detect(detectors, image, args.repeats, bool(index % 2)))
            local.append(row)
            difference = row['0']['count'] != row['640']['count']
            if index == 0 or difference and not difference_saved:
                preview(out / 'previews' / f'{video.stem}-sample-{index}.jpg', image, row)
            difference_saved |= difference
        rows.extend(local)
        s = dict(video=video.name, frames=len(local), source_fps=fps,
                 count_difference_frames=sum(r['0']['count'] != r['640']['count'] for r in local))
        for side in MODES:
            key = str(side)
            timings = sorted(t for r in local for t in r[key]['detection_ms'])
            s[key] = dict(detections=sum(r[key]['count'] for r in local), empty_frames=sum(not r[key]['count'] for r in local),
                          median_ms=statistics.median(timings), p95_ms=timings[min(len(timings)-1, int(.95*len(timings)))])
        per_video.append(s)
        if video.name in labels:
            truth = {}
            for f in labels[video.name]['faces']:
                truth.setdefault(f['frame_id'], []).append(f)
            cap = cv2.VideoCapture(str(video))
            try:
                for frame_id in range(max(truth) + 1):
                    ok, image = cap.read()
                    if not ok:
                        raise RuntimeError('Cannot decode annotated frame in ' + video.name)
                    if frame_id not in truth:
                        continue
                    gt = truth[frame_id]
                    row = dict(video=video.name, frame_id=frame_id, gt_boxes=[f['bbox'] for f in gt], gt_count=len(gt),
                               **detect(detectors, image, args.repeats, bool(frame_id % 2)))
                    for side in MODES:
                        key = str(side)
                        pairs, missed, extra = match_faces([dict(bbox=b) for b in row[key]['boxes']], gt)
                        row[key].update(matched=len(pairs), missed=len(missed), unmatched_predictions=len(extra))
                    annotated.append(row)
                    preview(out / 'ground-truth-previews' / f'{video.stem}-frame-{frame_id}.jpg', image, row, gt)
            finally:
                cap.release()
        print(f'[{number}/{len(videos)}] {video.name}: faces original={s["0"]["detections"]}, 640={s["640"]["detections"]}', flush=True)
    gt_summary = {}
    total = sum(r['gt_count'] for r in annotated)
    for side in MODES:
        key = str(side)
        matched = sum(r[key]['matched'] for r in annotated)
        gt_summary[key] = dict(gt_faces=total, matched=matched, missed=total-matched,
            recall=matched / total if total else None, unmatched_predictions=sum(r[key]['unmatched_predictions'] for r in annotated),
            missed_frames=[dict(video=r['video'], frame_id=r['frame_id'], missed=r[key]['missed']) for r in annotated if r[key]['missed']])
    save(out / 'sampled-frames.json', rows)
    save(out / 'ground-truth.json', annotated)
    save(out / 'summary.json', dict(videos=len(videos), sampled_frames=len(rows), annotated_frames=len(annotated),
         labelled_detection=gt_summary, per_video=per_video,
         scope='Detector only: exact annotated decoded frame IDs, IoU>=0.5. Mixkit counts are not recall/accuracy. Timings are not end-to-end stream FPS.'))
    with (out / 'per-video.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['video', 'frames', 'mode', 'detections', 'empty_frames', 'median_ms', 'p95_ms'])
        for s in per_video:
            for side in MODES:
                v = s[str(side)]
                writer.writerow([s['video'], s['frames'], side, v['detections'], v['empty_frames'], v['median_ms'], v['p95_ms']])
    (out / 'README.txt').write_text('Baseline only; production settings unchanged.\n'
        'GT previews: orange=existing label, green=detector output.\n'
        'Labels are unchanged. Exact decoded frame IDs, IoU>=0.5. No timestamp shifting.\n'
        'Warmup excluded; mode order alternates; repeats recorded in environment.json.\n'
        'Only detector timings; no emotion model, HTTP, stream scheduler or JPEG timing.\n'
        'No environment variables, process inventory, credentials or disk statistics collected.\n', encoding='utf-8')
    if args.baseline is not None:
        compare_baseline(out, args.baseline.resolve())
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(out))
    print('Labelled detection:', json.dumps(gt_summary, ensure_ascii=False), flush=True)
    print('Results ZIP:', archive, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threshold', type=float, default=None, help='YuNet score threshold; default uses server env or 0.9')
    parser.add_argument('--baseline', type=Path, default=None, help='Existing baseline directory to compare without overwriting it')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    run(args)
