"""Balanced CPU microbenchmark on the current MVP implementation.
No repository changes, training, or video encoding. Old adapter copied verbatim
from benchmark_ml_three_models.py. Each mode runs in a fresh Python process.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import subprocess
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

def peak_rss_bytes():
    """Process lifetime peak resident memory, not machine RAM or child RSS."""
    if os.name == 'nt':
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (field, ctypes.c_size_t) for field in (
                    'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                    'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]

        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        get_memory = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
        get_memory.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == 'Darwin' else value * 1024)

def sha256_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def timed(fn):
    start_cpu = time.process_time()
    start_wall = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start_wall, time.process_time() - start_cpu

def summarize(wall, cpu, units):
    total = sum(wall)
    cores = os.cpu_count() or 1
    return {
        'calls': len(wall), 'units_processed': units,
        'wall_seconds': total, 'cpu_seconds_python_process': sum(cpu),
        'mean_call_ms': statistics.mean(wall) * 1000,
        'median_call_ms': statistics.median(wall) * 1000,
        'p95_call_ms_nearest_rank': sorted(wall)[math.ceil(.95 * len(wall)) - 1] * 1000,
        'units_per_second': units / total,
        'cpu_percent_one_logical_core': 100 * sum(cpu) / total,
        'cpu_percent_of_logical_capacity': 100 * sum(cpu) / (total * cores),
        'process_lifetime_peak_rss_mib': peak_rss_bytes() / 1048576,
        'wall_samples_seconds': wall, 'cpu_samples_seconds': cpu,
    }

HEAD_SHA = '679fc59b47503669e11958342e1b3a4d31e344ac845c2b77fc3782fbc353b4ab'

PAIR_SHA = '8f3bff18af61ac63a50c1704ba8688e2b24fb37f3c034e26a299bb9155d80b14'

V35_SHA = '5df377edda8c3056b225411261a7cbf601bc27e92c4e682b4dbdd26a893e84c2'

VIDEO_SHA = 'e3ae937d4e249587b5cae7b5ae52097a2127686da7b2fa640bb26f72426afe7a'

BACKBONE_SHA = '4f4d8eaa688c56f4d8585a9fe9cbd9a567ccec5b9182212f35a857647007d2b2'

CLASSES = ('angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise')

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def verify_file(path, digest):
    require(path is not None and path.is_file(), f'Missing file: {path}')
    require(sha256_file(path) == digest, f'SHA256 mismatch: {path}')

def apply_an(x, weights, bias, delta, pair_bias):
    import numpy as np
    from scipy.special import expit
    z = x @ weights.T + bias
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    a, b = 0, 4
    top = np.argsort(-p, axis=1, kind='stable')[:, :2]
    route = ((top == a) | (top == b)).all(1)
    margin = np.log(np.maximum(p[:, a], 1e-30)) - np.log(np.maximum(p[:, b], 1e-30))
    score = expit(margin + x @ delta + pair_bias)
    mass = p[:, a] + p[:, b]
    out = p.copy()
    out[route, a] = mass[route] * score[route]
    out[route, b] = mass[route] - out[route, a]
    old, new = p.argmax(1), out.argmax(1)
    take = route & (new != old) & np.isin(new, [a, b])
    out[~take] = p[~take]
    other = [1, 2, 3, 5, 6]
    require(np.array_equal(out[:, other], p[:, other]) and np.allclose(out.sum(1), p.sum(1), atol=1e-6)
            and np.isfinite(out).all(), 'AN36 probability invariant failed')
    return out

def make_an36(head_path, pair_path):
    import cv2
    import numpy as np
    import torch
    from app import ml
    from scipy.special import expit  # import once, outside repeated inference

    @lru_cache(maxsize=1)
    def load():
        verify_file(head_path, HEAD_SHA)
        verify_file(pair_path, PAIR_SHA)
        with np.load(head_path, allow_pickle=False) as d:
            require(tuple(d['classes'].tolist()) == CLASSES, 'AN36 head class order')
            w, b = d['weights'].copy(), d['bias'].copy()
        with np.load(pair_path, allow_pickle=False) as d:
            require(tuple(d['classes'].tolist()) == CLASSES, 'AN36 pair class order')
            delta, pb = d['AN_delta'].copy(), float(d['AN_bias'])
        require(w.shape == (7, 1408) and b.shape == (7,) and delta.shape == (1408,)
                and all(np.isfinite(v).all() for v in (w, b, delta, pb)), 'Invalid AN36 arrays')
        model = ml._get_model()
        require(tuple(ml.EMOTION_MAP[model.idx_to_emotion_class[i]] for i in range(7)) == CLASSES,
                'Backbone class order mismatch')
        backbone = model.model.cpu().eval().requires_grad_(False)
        require(ml._backbone_fingerprint(backbone) == BACKBONE_SHA, 'Backbone fingerprint mismatch')
        return model, backbone, w, b, delta, pb

    @torch.no_grad()
    def predict(faces_bgr):
        if not faces_bgr:
            return []
        rgb = []
        for face in faces_bgr:
            require(isinstance(face, np.ndarray) and face.dtype == np.uint8 and face.ndim == 3
                    and face.shape[2] == 3 and face.size > 0, 'Invalid BGR crop')
            rgb.append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        model, backbone, w, b, delta, pb = load()
        inputs = torch.stack([model._preprocess(face) for face in rgb]).cpu()
        require(inputs.shape == (len(rgb), 3, 260, 260), 'Unexpected input shape')
        features = backbone(inputs)
        require(features.shape == (len(rgb), 1408) and torch.isfinite(features).all(), 'Invalid features')
        p = apply_an(features.detach().cpu().numpy(), w, b, delta, pb)
        return [{'emotion': CLASSES[int(i)], 'confidence': float(row[i])}
                for row, i in zip(p, p.argmax(1), strict=True)]

    return predict

MODES = ('original', 'v35', 'adapter', 'integrated')
# Williams design: each mode occupies each position once; each directed
# adjacent pair occurs once. No choice of order based on observed results.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
CROP_SHA = '0ca03ded59a620971f917ce3a34bbf62e721d53e3934e2977d5be4b64d2e259c'
ENV_KEYS = ('EMOTION_ML_V33_WEIGHTS', 'EMOTION_ML_V35',
            'EMOTION_ML_AN36_HEAD', 'EMOTION_ML_AN36_PAIR')


def write_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def worker(a):
    repo = a.repo.resolve()
    require(Path.cwd().resolve() == repo, 'Worker must run from MVP root')
    sys.path.insert(0, str(repo))
    verify_file(a.video, VIDEO_SHA)
    verify_file(a.weights, V35_SHA)
    verify_file(a.head, HEAD_SHA)
    verify_file(a.pair, PAIR_SHA)
    for key in ENV_KEYS:
        os.environ.pop(key, None)
    os.environ['EMOTION_DEVICE'] = 'cpu'
    os.environ['EMOTION_TORCH_THREADS'] = str(a.threads)
    if a.worker == 'v35':
        os.environ.update(EMOTION_ML_V33_WEIGHTS=str(a.weights.resolve()), EMOTION_ML_V35='1')
    if a.worker == 'integrated':
        os.environ.update(EMOTION_ML_AN36_HEAD=str(a.head.resolve()), EMOTION_ML_AN36_PAIR=str(a.pair.resolve()))
    import cv2
    import numpy as np
    import torch
    from app import ml
    from app.config import Settings
    from app.media import inspect_video
    from app.video import FaceDetector, sample_frames
    require(Path(ml.__file__).resolve() == repo / 'app/ml.py', 'Wrong app module')
    require(ml.V33_HEAD_SHA256 == V35_SHA and ml.V33_BACKBONE_SHA256 == BACKBONE_SHA,
            'Wrong V35 or backbone identity')
    require(ml.AN36_HEAD_ENV == ENV_KEYS[2] and ml.AN36_PAIR_ENV == ENV_KEYS[3], 'AN36 is not integrated')
    torch.set_num_threads(a.threads)
    settings = Settings()
    video_info = inspect_video(a.video, settings)
    crops, locations = [], []
    detector = FaceDetector()
    with closing(sample_frames(a.video, settings.analysis_fps)) as frames:
        for timestamp, frame in frames:
            for box, crop in detector.detect(frame):
                crops.append(crop)
                locations.append({'timestamp_ms': timestamp, 'bbox': list(box)})
                if len(crops) == 12:
                    break
            if len(crops) == 12:
                break
    del detector
    require(len(crops) == 12, 'Expected 12 crops')
    h = hashlib.sha256()
    for crop in crops:
        h.update(str(crop.shape).encode())
        h.update(crop.tobytes())
    require(h.hexdigest() == CROP_SHA, 'Historical crop hash differs')
    require(ml._get_model.cache_info().currsize == 0, 'Model was loaded before cold timing')
    # Separate setup timing because the old adapter imports scipy at creation,
    # whereas the integrated code imports it on the first predict. Compare sum
    # as well as first predict, so we do not mistake an import for a hot cost.
    predict, setup, setup_cpu = timed(lambda: make_an36(a.head, a.pair) if a.worker == 'adapter' else ml.predict)
    first, cold, cold_cpu = timed(lambda: predict(crops[:1]))
    if a.worker == 'integrated':
        from app import ml_an36
        require((ml_an36.HEAD_SHA256, ml_an36.PAIR_SHA256, ml_an36.BACKBONE_SHA256) == (HEAD_SHA, PAIR_SHA, BACKBONE_SHA), 'Wrong integrated AN36 identity')
        require(ml_an36._load.cache_info().currsize == 1, 'Integrated head not loaded')
    require(ml._get_model.cache_info().currsize == 1, 'Model not loaded')
    require(ml._get_v33.cache_info().currsize == (1 if a.worker == 'v35' else 0), 'Unexpected V35 load state')
    def valid(result, size):
        require(len(result) == size and all(r['emotion'] in CLASSES and math.isfinite(float(r['confidence'])) and 0 <= float(r['confidence']) <= 1 for r in result), 'Invalid prediction')
    valid(first, 1)
    r = {'mode': a.worker, 'round': a.round, 'position': a.position,
         'utc': datetime.now(timezone.utc).isoformat(),
         'environment': {'platform': platform.platform(), 'processor': platform.processor(), 'python': platform.python_version(),
                         'logical_cpus': os.cpu_count(), 'torch': torch.__version__, 'torch_threads': torch.get_num_threads(),
                         'torch_interop_threads': torch.get_num_interop_threads(), 'opencv': cv2.__version__,
                         'opencv_threads': cv2.getNumThreads(), 'numpy': np.__version__, 'scipy': version('scipy'), 'device': 'cpu'},
         'source': {'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
                    'ml': sha256_file(repo/'app/ml.py'), 'ml_an36': sha256_file(repo/'app/ml_an36.py'),
                    'video': sha256_file(repo/'app/video.py'), 'script': sha256_file(Path(__file__))},
         'input': {'video_sha256': VIDEO_SHA, 'crop_sha256': h.hexdigest(), 'locations': locations,
                   'video_info': video_info.model_dump(), 'analysis_fps': settings.analysis_fps},
         'weights': {'v35': V35_SHA, 'head': HEAD_SHA, 'pair': PAIR_SHA, 'backbone': BACKBONE_SHA},
         'protocol': {'calls': a.calls, 'warmup': 5, 'batch_sizes': [1,4], 'p95': 'nearest rank'},
         'cold': {'setup_s': setup, 'setup_cpu_s': setup_cpu, 'first_predict_s': cold,
                  'first_predict_cpu_s': cold_cpu, 'combined_s': setup+cold}, 'ml': {}, 'predictions': {}}
    for size in (1,4):
        def batch(i):
            return [crops[(i*size+j)%12] for j in range(size)]
        for i in range(5):
            valid(predict(batch(i)), size)
        wall, cpu, preds = [], [], []
        for i in range(a.calls):
            inputs = batch(i)
            result, w, c = timed(lambda: predict(inputs))
            valid(result, size)
            wall.append(w); cpu.append(c)
            preds.append(result)
        r['ml'][str(size)] = summarize(wall, cpu, size*a.calls)
        r['predictions'][str(size)] = preds
        print(f'{a.worker}: batch {size} mean {r["ml"][str(size)]["mean_call_ms"]:.2f} ms, P95 {r["ml"][str(size)]["p95_call_ms_nearest_rank"]:.2f} ms', flush=True)
    write_json(a.out, r)


def compare(directory):
    reports = {}
    for rnd, order in enumerate(ORDERS, 1):
        reports[rnd] = {}
        for pos, index in enumerate(order, 1):
            mode = MODES[index]
            r = json.loads((directory / f'round-{rnd}-{mode}.json').read_text(encoding='utf-8'))
            require((r['round'],r['position'],r['mode']) == (rnd,pos,mode), 'Wrong round identity')
            reports[rnd][mode] = r
    base = reports[1]['original']
    delta_max = 0.0
    for rnd, group in reports.items():
        for mode, r in group.items():
            for key in ('environment','source','input','weights','protocol'):
                require(r[key] == base[key], f'Mismatch {key}, round {rnd}, {mode}')
            for size in (1,4):
                b = str(size); m = r['ml'][b]
                require(len(m['wall_samples_seconds']) == r['protocol']['calls'] == len(r['predictions'][b]), 'Missing samples')
                require(m['units_processed'] == size*r['protocol']['calls'], 'Wrong units')
                # Compare AN36 paths, both across rounds and within a round.
                reference = reports[1]['adapter' if mode in ('adapter','integrated') else mode]['predictions'][b]
                for x,y in zip(reference,r['predictions'][b],strict=True):
                    for p,q in zip(x,y,strict=True):
                        require(p['emotion']==q['emotion'], f'Prediction class mismatch {rnd}/{mode}/batch {size}')
                        delta=abs(float(p['confidence'])-float(q['confidence']))
                        require(delta <= 1e-5, f'Confidence mismatch {rnd}/{mode}/batch {size}: {delta}')
                        if mode in ('adapter','integrated'):
                            delta_max=max(delta_max,delta)
    metrics = [('Setup + first predict (s)',lambda r:r['cold']['combined_s']),
               ('Setup (s)',lambda r:r['cold']['setup_s']),
               ('First predict only (s)',lambda r:r['cold']['first_predict_s'])]
    for size in ('1','4'):
        for label,key in [('mean (ms)','mean_call_ms'),('median (ms)','median_call_ms'),('P95 (ms)','p95_call_ms_nearest_rank'),('faces/s','units_per_second')]:
            metrics.append((f'Batch {size} {label}',lambda r,s=size,k=key:r['ml'][s][k]))
    metrics.append(('Peak Python RSS (MiB; ML only)',lambda r:r['ml']['4']['process_lifetime_peak_rss_mib']))
    lines=['PASS: same input, source, environment and protocol in all 16 runs.',
           f'PASS: AN36 class parity across all timed batches; max confidence delta {delta_max:.9g}.',
           '', 'Median of four per-process measurements (not a pooled P95):', '',
           '| Metric | Original | V35 | Adapter | Integrated | Integrated vs Adapter | Integrated vs V35 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    summary={}
    for label, fn in metrics:
        vals={m:[fn(reports[i][m]) for i in reports] for m in MODES}
        med={m:statistics.median(v) for m,v in vals.items()}
        ratios={m:[100*(x/y-1) for x,y in zip(vals['integrated'],vals[m],strict=True)] for m in ('adapter','v35') if all(y>0 for y in vals[m])}
        # For tiny setup durations the percent ratios are not useful.
        ratio_text=lambda m: f'{statistics.median(ratios[m]):+.2f}%' if m in ratios and label!='Setup (s)' else 'n/a'
        lines.append('| '+label+' | '+' | '.join(f'{med[m]:.3f}' for m in MODES)+' | '+ratio_text('adapter')+' | '+ratio_text('v35')+' |')
        summary[label]={'per_round':vals,'median':med,'paired_percent':ratios}
    lines+=['','Per-round batch 1 mean / P95 (ms):','','| Round | Original | V35 | Adapter | Integrated | Integrated vs Adapter (mean) |','|---|---:|---:|---:|---:|---:|']
    for i,group in reports.items():
        vals=[group[m]['ml']['1'] for m in MODES]
        lines.append(f'| {i} | '+' | '.join(f'{v["mean_call_ms"]:.2f} / {v["p95_call_ms_nearest_rank"]:.2f}' for v in vals)+f' | {100*(vals[3]["mean_call_ms"]/vals[2]["mean_call_ms"]-1):+.2f}% |')
    lines+=['','Relative changes are medians of paired per-round percentage changes, not ratios of column medians.',
            'ML-only diagnostic; no video throughput or whole-pipeline RAM/CPU measurement. First-call time excludes common imports and crop collection. Cold combined includes mode-specific setup. No independent accuracy or significance claim.']
    output='\n'.join(lines)+'\n'
    (directory/'comparison.md').write_text(output,encoding='utf-8')
    (directory/'summary.json').write_text(json.dumps({'metrics':summary,'max_an36_confidence_delta':delta_max,'round_orders':[[MODES[j] for j in o] for o in ORDERS]},indent=2,allow_nan=False),encoding='utf-8')
    print(output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path); p.add_argument('--video',type=Path)
    p.add_argument('--weights',type=Path); p.add_argument('--head',type=Path); p.add_argument('--pair',type=Path)
    p.add_argument('--out',type=Path); p.add_argument('--threads',type=int,default=8)
    p.add_argument('--calls',type=int,default=60); p.add_argument('--worker',choices=MODES)
    p.add_argument('--round',type=int); p.add_argument('--position',type=int); p.add_argument('--compare',type=Path)
    a=p.parse_args()
    if a.compare:
        compare(a.compare.resolve()); return
    for k in ('repo','video','weights','head','pair','out'):
        if getattr(a,k) is None: p.error(f'--{k} is required')
        setattr(a,k,getattr(a,k).resolve())
    require(a.threads>0 and a.calls>=20, 'Use positive threads and at least 20 calls')
    if a.worker:
        worker(a); return
    require((a.repo/'app/ml_an36.py').is_file(), 'Integrated AN36 missing')
    for path,digest in ((a.video,VIDEO_SHA),(a.weights,V35_SHA),(a.head,HEAD_SHA),(a.pair,PAIR_SHA)):
        verify_file(path,digest)
    a.out.mkdir(parents=True,exist_ok=False)
    common=[sys.executable,str(Path(__file__).resolve()),'--repo',str(a.repo),'--video',str(a.video),'--weights',str(a.weights),'--head',str(a.head),'--pair',str(a.pair),'--threads',str(a.threads),'--calls',str(a.calls)]
    for rnd, order in enumerate(ORDERS,1):
        for pos,idx in enumerate(order,1):
            mode=MODES[idx]
            print(f'\n=== Round {rnd}/4, position {pos}/4: {mode} ===',flush=True)
            subprocess.run(common+['--worker',mode,'--round',str(rnd),'--position',str(pos),'--out',str(a.out/f'round-{rnd}-{mode}.json')],cwd=a.repo,check=True)
    compare(a.out)

if __name__=='__main__':
    main()
