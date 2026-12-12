"""Local fixed-crop JPEG experiment using the existing MVP evaluation and AN36 adapter.
Run from the MVP root, with benchmark_ml_three_models.py beside this script.
One process per mode. No changes to application files or labels.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path
from collections import Counter

from benchmark_ml_three_models import (
    make_an36, verify_file, sha256_file, require,
    V35_SHA, HEAD_SHA, PAIR_SHA, BACKBONE_SHA, CLASSES,
)

PATCH = {('utemo_angry_actor8_002.mp4', 105): 'angry',
         ('utemo_surprise_actor3_009.mp4', 120): 'surprise'}
EXPECTED = {'original': (20, 19), 'v35': (21, 21), 'an36': (23, 23)}
MODES = tuple(EXPECTED)
QUALITIES = ('clean', 'jpeg_75', 'jpeg_50', 'jpeg_25')


def corrected(metadata, predictions):
    return [dict(p, true=PATCH.get((r['video'], r['frame_id']), p['true']))
            for r, p in zip(metadata, predictions, strict=True)]


def compare(folder):
    reports = {m: json.loads((folder / f'jpeg-{m}.json').read_text(encoding='utf-8')) for m in MODES}
    baseline = reports['original']
    for m, r in reports.items():
        require(r['mode'] == m, 'Wrong report mode')
        for k in ('environment', 'analysis_fps', 'input_sha256', 'videos', 'samples', 'protocol', 'label_patch'):
            require(r[k] == baseline[k], f'{m}: mismatch in {k}')
        require(tuple(r['conditions']) == QUALITIES, f'{m}: conditions mismatch')
        for q in QUALITIES:
            require(r['conditions'][q]['image_sha256'] == baseline['conditions'][q]['image_sha256'], f'{m}/{q}: images differ')
        require(r['weight_hashes'] == ({'v35': V35_SHA} if m == 'v35' else {'head': HEAD_SHA, 'pair': PAIR_SHA} if m == 'an36' else {}), f'{m}: unexpected weights')
    require(len({baseline['conditions'][q]['image_sha256'] for q in QUALITIES}) == 4, 'JPEG conditions did not produce distinct inputs')
    lines = ['PASS: identical environment, sample identities, labels and JPEG inputs across models.', '',
             '| Condition | Original correct | V35 correct | AN36 correct | Original changed | V35 changed | AN36 changed |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for q in QUALITIES:
        ms = [reports[m]['conditions'][q]['metrics'] for m in MODES]
        vals = [f"{v['n_correct']}/{v['n_matched']}" for v in ms] + [str(v['changed_vs_clean']) for v in ms]
        lines.append('| ' + ' | '.join([q] + vals) + ' |')
    lines += ['', '| Mode | Clean F1 (fixed 7, original labels) | Clean F1 (fixed 7, corrected labels) | Corrected clean correct |', '|---|---:|---:|---:|']
    for m in MODES:
        c = reports[m]['conditions']['clean']; a, b = c['metrics'], c['metrics_corrected']
        lines.append(f"| {m} | {a['macro_f1_all7_matched']:.6f} | {b['macro_f1_all7_matched']:.6f} | {b['n_correct']}/{b['n_matched']} |")
        got = (a['n_correct'], b['n_correct'])
        if got != EXPECTED[m]:
            lines.append(f'WARNING: {m} clean counts {got} differ from historical counts {EXPECTED[m]}; investigate before PR.')
    lines += ['', 'Clean classification errors (original / corrected labels):']
    for m in MODES:
        lines.append(f'\n{m}:')
        c = reports[m]['conditions']['clean']
        for r, p, pc in zip(baseline['samples'], c['predictions'], corrected(baseline['samples'], c['predictions']), strict=True):
            if p['pred'] != p['true'] or pc['pred'] != pc['true']:
                lines.append(f"  {r['video']} frame={r['frame_id']} GT={p['true']}/{pc['true']} pred={p['pred']}")
    lines += ['', 'Fixed detected crops only; no detector robustness or independent generalization claim.', 'Clean counts are a regression check, not proof of per-sample equivalence to frozen replay.']
    result = '\n'.join(lines) + '\n'
    (folder / 'jpeg-comparison.md').write_text(result, encoding='utf-8')
    print(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compare', type=Path)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--mode', choices=MODES)
    p.add_argument('--video-dir', type=Path)
    p.add_argument('--label-dir', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--head', type=Path)
    p.add_argument('--pair', type=Path)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if args.compare:
        compare(args.compare)
        return
    require(args.mode and args.video_dir and args.label_dir and args.out, 'Missing required run arguments')
    require(args.threads > 0 and not args.out.exists(), 'Positive threads and new output required')
    repo = args.repo.resolve()
    require(Path.cwd().resolve() == repo and (repo / 'app/ml.py').is_file(), 'Run from MVP root')
    require(args.video_dir.is_dir() and args.label_dir.is_dir(), 'Missing video/label directory')
    sys.path.insert(0, str(repo))
    os.environ.pop('EMOTION_ML_V33_WEIGHTS', None)
    os.environ.pop('EMOTION_ML_V35', None)
    os.environ.pop('EMOTION_ML_AN36_HEAD', None)
    os.environ.pop('EMOTION_ML_AN36_PAIR', None)
    hashes = {}
    if args.mode == 'v35':
        verify_file(args.weights, V35_SHA)
        hashes = {'v35': V35_SHA}
        os.environ['EMOTION_ML_V33_WEIGHTS'] = str(args.weights.resolve())
        os.environ['EMOTION_ML_V35'] = '1'
    if args.mode == 'an36':
        verify_file(args.head, HEAD_SHA); verify_file(args.pair, PAIR_SHA)
        hashes = {'head': HEAD_SHA, 'pair': PAIR_SHA}
    import cv2
    import torch
    from app import ml
    from app.config import Settings
    from scripts import check_ml_input_quality as old
    require(Path(ml.__file__).resolve() == repo / 'app/ml.py', 'Wrong app module')
    require(Path(old.__file__).resolve() == repo / 'scripts/check_ml_input_quality.py', 'Wrong evaluation module')
    require(ml.V33_HEAD_SHA256 == V35_SHA and ml.V33_BACKBONE_SHA256 == BACKBONE_SHA, 'Unexpected MVP model')
    require(tuple(old.CLASSES) == CLASSES and tuple(old.QUALITIES) == (None, 75, 50, 25), 'Unexpected protocol')
    torch.set_num_threads(args.threads)
    predict = make_an36(args.head, args.pair) if args.mode == 'an36' else ml.predict
    fps = Settings().analysis_fps
    samples, videos = old.collect(args.video_dir, args.label_dir, fps)
    metadata = [r for r, _ in samples]
    require(len(videos) == 9 and sum(v['n_gt'] for v in videos) == 27 and sum(v['n_sampled_gt'] for v in videos) == 27 and len(samples) == 24, 'Expected historical 9 videos, 27 labels and 24 matched faces')
    # Verify both original labels and the absence of the missed face from matched samples.
    for (name, frame), new in PATCH.items():
        gt = [json.loads(path.read_text(encoding='utf-8')) for path in args.label_dir.glob('*.json') if not path.name.startswith('_')]
        rows = [f for g in gt if g['video'] == name for f in g['faces'] if f['frame_id'] == frame]
        require(len(rows) == 1 and rows[0]['emotion'] == 'neutral', f'Original label mismatch {name}:{frame}')
    require(sum((r['video'], r['frame_id']) == ('utemo_angry_actor8_002.mp4', 105) for r in metadata) == 0, 'Expected missed face 105')
    require(sum((r['video'], r['frame_id']) == ('utemo_surprise_actor3_009.mp4', 120) for r in metadata) == 1, 'Expected one matched face 120')
    report = {'mode': args.mode, 'environment': {'platform': platform.platform(), 'python': platform.python_version(), 'torch': torch.__version__, 'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(), 'opencv': cv2.__version__, 'opencv_threads': cv2.getNumThreads(), 'logical_cpus': os.cpu_count()}, 'analysis_fps': fps, 'weight_hashes': hashes,
              'protocol': 'Original MVP collect, JPEG roundtrip and metrics. Fixed BGR crops, no redetection or tuning; reused labels.', 'input_sha256': hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest(), 'videos': videos, 'samples': metadata,
              'label_patch': [{'video': n, 'frame_id': f, 'old': 'neutral', 'new': v} for (n, f), v in PATCH.items()], 'conditions': {}}
    clean = None
    for quality in old.QUALITIES:
        key = 'clean' if quality is None else f'jpeg_{quality}'
        rows, h = [], hashlib.sha256()
        for r, crop in samples:
            image = old.jpeg_roundtrip(crop, quality)
            h.update(image.tobytes())
            result = predict([image]); require(len(result) == 1, 'Wrong prediction count')
            pred, conf = result[0]['emotion'], float(result[0]['confidence'])
            require(pred in CLASSES and math.isfinite(conf) and 0 <= conf <= 1, 'Invalid prediction')
            rows.append({'true': r['true'], 'pred': pred, 'confidence': conf})
        if clean is None: clean = rows
        m = old.metrics(rows, clean); mc = old.metrics(corrected(metadata, rows), corrected(metadata, clean))
        report['conditions'][key] = {'metrics': m, 'metrics_corrected': mc, 'image_sha256': h.hexdigest(), 'predictions': rows}
        print(f'{args.mode} {key}: {m["n_correct"]}/{m["n_matched"]}; F1(all7)={m["macro_f1_all7_matched"]:.6f}; corrected={mc["n_correct"]}/{mc["n_matched"]}; changed={m["changed_vs_clean"]}', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(f'Report: {args.out}', flush=True)


if __name__ == '__main__':
    main()
