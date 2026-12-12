"""Reproducible CPU benchmark for the public predict contract and file pipeline.
Run from the clean MVP repository root. AN36 is a diagnostic adapter only.
Each model mode must run in its own fresh process.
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
from collections import Counter
from functools import lru_cache
import tempfile
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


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


# Fixed identities from the frozen candidate manifest and the prior benchmark.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['original', 'v35', 'an36'], required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--head', type=Path)
    parser.add_argument('--pair', type=Path)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--calls', type=int, default=24)
    parser.add_argument('--video-repeats', type=int, default=3)
    args = parser.parse_args()
    repo = args.repo.resolve()
    require((repo / 'app/ml.py').is_file(), 'Invalid MVP repo')
    require(Path.cwd().resolve() == repo, 'Run from the MVP root')
    sys.path.insert(0, str(repo))
    verify_file(args.video, VIDEO_SHA)
    if args.mode == 'v35':
        verify_file(args.weights, V35_SHA)
    if args.mode == 'an36':
        verify_file(args.head, HEAD_SHA)
        verify_file(args.pair, PAIR_SHA)
    if args.threads < 1 or args.calls < 1 or args.video_repeats < 1:
        parser.error('threads, calls and video-repeats must be positive')
    if args.out.exists():
        parser.error('Report already exists; use another output path')
    if not args.video.is_file():
        parser.error('Video not found')
    if args.mode == 'v35' and (args.weights is None or not args.weights.is_file()):
        parser.error('V35 requires --weights pointing to the verified classifier')
    os.environ.pop('EMOTION_ML_V33_WEIGHTS', None)
    os.environ.pop('EMOTION_ML_V35', None)
    os.environ.pop('EMOTION_ML_AN36_HEAD', None)
    os.environ.pop('EMOTION_ML_AN36_PAIR', None)
    if args.mode == 'v35':
        os.environ['EMOTION_ML_V33_WEIGHTS'] = str(args.weights.resolve())
        os.environ['EMOTION_ML_V35'] = '1'

    import cv2
    import torch
    from app.analysis import VideoAnalyzer
    from app.config import Settings
    from app.media import inspect_video
    from app import ml
    require(hasattr(ml, '_get_v33') and ml.V33_HEAD_SHA256 == V35_SHA
            and ml.V33_BACKBONE_SHA256 == BACKBONE_SHA, 'MVP ML does not support verified V35')
    require(Path(ml.__file__).resolve() == (repo / 'app/ml.py').resolve(), 'Wrong app module')
    predict = make_an36(args.head, args.pair) if args.mode == 'an36' else ml.predict
    from app.video import FaceDetector, sample_frames

    torch.set_num_threads(args.threads)
    settings = Settings()
    if args.video.stat().st_size > settings.max_upload_bytes:
        parser.error('Video exceeds MVP size limit')
    video = inspect_video(args.video, settings)
    # Freeze input crops before timing; same deterministic selection for both modes.
    crops, locations = [], []
    detector = FaceDetector()
    with closing(sample_frames(args.video, settings.analysis_fps)) as frames:
        for timestamp, frame in frames:
            for bbox, crop in detector.detect(frame):
                crops.append(crop)
                locations.append({'timestamp_ms': timestamp, 'bbox': list(bbox)})
                if len(crops) == 12:
                    break
            if len(crops) == 12:
                break
    if len(crops) != 12:
        raise RuntimeError('Need at least 12 detected faces in the benchmark video')
    del detector
    h = hashlib.sha256()
    for crop in crops:
        h.update(str(crop.shape).encode())
        h.update(crop.tobytes())
    print(f'{args.mode}: 12 crops, SHA256={h.hexdigest()}', flush=True)
    first, cold_wall, cold_cpu = timed(lambda: predict(crops[:1]))
    if len(first) != 1:
        raise RuntimeError('Invalid first inference result')
    report = {
        'mode': args.mode, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                        'processor': platform.processor(), 'logical_cpus': os.cpu_count(),
                        'torch': torch.__version__, 'torch_threads': torch.get_num_threads(),
                        'torch_interop_threads': torch.get_num_interop_threads(),
                        'opencv': cv2.__version__, 'opencv_threads': cv2.getNumThreads(),
                        'cuda_available': torch.cuda.is_available(), 'inference_device': 'cpu'},
        'input': {'video': args.video.name, 'video_sha256': sha256_file(args.video),
                  'video_info': video.model_dump(), 'analysis_fps': settings.analysis_fps,
                  'crop_sha256': h.hexdigest(), 'crop_locations': locations,
                  'crop_shapes': [list(c.shape) for c in crops]},
        'classifier_sha256': V35_SHA if args.mode == 'v35' else HEAD_SHA if args.mode == 'an36' else None,
        'pair_sha256': PAIR_SHA if args.mode == 'an36' else None,
        'model_implementation': 'AN36 diagnostic adapter; frozen backbone, real RGB preprocessing and inference' if args.mode == 'an36' else 'app.ml.predict',
        'app_ml_sha256': sha256_file(repo / 'app/ml.py'),
        'benchmark_sha256': sha256_file(Path(__file__)),
        'first_prediction': first,
        'reference_crop_sha256': '0ca03ded59a620971f917ce3a34bbf62e721d53e3934e2977d5be4b64d2e259c',
        'first_predict_including_model_load': {'wall_seconds': cold_wall, 'cpu_seconds': cold_cpu},
        'protocol': {'warmup_calls_per_batch': 3, 'timed_calls_per_batch': args.calls,
                     'batch_sizes': [1, 4], 'video_repeats': args.video_repeats,
                     'p95': 'nearest rank, per predict call',
                     'cpu_scope': 'Python process only; video wall includes FFmpeg, CPU excludes child processes',
                     'ram_scope': 'lifetime peak Python process RSS/working set including imports and crop preparation; cumulative across phases'},
        'ml': {},
    }
    for size in (1, 4):
        def batch(i):
            return [crops[(i * size + j) % len(crops)] for j in range(size)]
        for i in range(3):
            predict(batch(i))
        wall, cpu = [], []
        for i in range(args.calls):
            inputs = batch(i)
            predictions, w, c = timed(lambda: predict(inputs))
            if len(predictions) != size:
                raise RuntimeError('Unexpected prediction count')
            wall.append(w)
            cpu.append(c)
        report['ml'][str(size)] = summarize(wall, cpu, size * args.calls)
        print(f'{args.mode}: batch {size}: {report["ml"][str(size)]["mean_call_ms"]:.2f} ms/call', flush=True)
    # Warm model; fresh detector and output encoder each time; no HTTP or JSON file serialization.
    video_runs = []
    with tempfile.TemporaryDirectory(prefix='ml26_bench_') as tmp:
        for i in range(args.video_repeats):
            output = Path(tmp) / f'out_{i}.mp4'
            def run():
                return VideoAnalyzer(predict).analyze(args.video, output, uuid4(), video,
                                                      settings.analysis_fps, lambda _: None)
            result, wall, cpu = timed(run)
            n_frames = len(result.frames)
            n_faces = sum(len(frame.faces) for frame in result.frames)
            geometry = [{'timestamp_ms': f.timestamp_ms, 'boxes': [list(face.bbox) for face in f.faces]} for f in result.frames]
            geometry_hash = hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()
            counts = dict(Counter(face.emotion for f in result.frames for face in f.faces))
            video_runs.append({'wall_seconds': wall, 'cpu_seconds_python_process': cpu,
                               'geometry_sha256': geometry_hash, 'emotion_counts': counts,
                               'frames': n_frames, 'faces': n_faces,
                               'frames_per_second': n_frames / wall,
                               'process_lifetime_peak_rss_mib': peak_rss_bytes() / 1048576})
            print(f'{args.mode}: video {i+1}/{args.video_repeats}: {wall:.2f}s, {n_frames} frames, {n_faces} faces', flush=True)
    if len({(r['frames'], r['faces'], r['geometry_sha256']) for r in video_runs}) != 1:
        raise RuntimeError('Inconsistent video frame or face counts')
    require(len({json.dumps(r['emotion_counts'], sort_keys=True) for r in video_runs}) == 1, 'Inconsistent emotion counts')
    report['video_runs'] = video_runs
    report['video_summary'] = summarize([r['wall_seconds'] for r in video_runs],
                                        [r['cpu_seconds_python_process'] for r in video_runs],
                                        sum(r['frames'] for r in video_runs))
    report['video_summary']['units'] = 'analyzed frames'
    report['video_summary']['source_duration_to_wall_ratio'] = (video.duration_ms / 1000 * len(video_runs) / sum(r['wall_seconds'] for r in video_runs))
    report['process_lifetime_peak_rss_mib'] = peak_rss_bytes() / 1048576
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f'Report: {args.out}', flush=True)


if __name__ == '__main__':
    main()
