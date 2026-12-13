"""Reproducible CPU benchmark for the public predict contract and file pipeline.
Run from the current MVP repository root. All modes use integrated app.ml.predict.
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
import subprocess
import sys
from collections import Counter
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
    os.environ['EMOTION_DEVICE'] = 'cpu'
    os.environ['EMOTION_TORCH_THREADS'] = str(args.threads)
    if args.mode == 'v35':
        os.environ['EMOTION_ML_V33_WEIGHTS'] = str(args.weights.resolve())
        os.environ['EMOTION_ML_V35'] = '1'
    if args.mode == 'an36':
        os.environ['EMOTION_ML_AN36_HEAD'] = str(args.head.resolve())
        os.environ['EMOTION_ML_AN36_PAIR'] = str(args.pair.resolve())

    import cv2
    import torch
    from app.analysis import VideoAnalyzer
    from app.config import Settings
    from app.media import inspect_video
    from app import ml
    require(hasattr(ml, '_get_v33') and ml.V33_HEAD_SHA256 == V35_SHA
            and ml.V33_BACKBONE_SHA256 == BACKBONE_SHA, 'MVP ML does not support verified V35')
    require(Path(ml.__file__).resolve() == (repo / 'app/ml.py').resolve(), 'Wrong app module')
    require((repo / 'app/ml_an36.py').is_file() and
            getattr(ml, 'AN36_HEAD_ENV', None) == 'EMOTION_ML_AN36_HEAD' and
            getattr(ml, 'AN36_PAIR_ENV', None) == 'EMOTION_ML_AN36_PAIR',
            'Integrated AN36 is missing')
    predict = ml.predict
    from app.video import FaceDetector, sample_frames

    torch.set_num_threads(args.threads)
    settings = Settings()
    if args.video.stat().st_size > settings.max_upload_bytes:
        parser.error('Video exceeds MVP size limit')
    video = inspect_video(args.video, settings)
    # Freeze input crops before timing; same deterministic selection for all modes.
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
    if args.mode == 'an36':
        from app import ml_an36
        require(ml_an36._load.cache_info().currsize == 1, 'Integrated AN36 was not loaded')
        require(ml_an36.HEAD_SHA256 == HEAD_SHA and ml_an36.PAIR_SHA256 == PAIR_SHA
                and ml_an36.BACKBONE_SHA256 == BACKBONE_SHA, 'Integrated AN36 identity mismatch')
    else:
        require(ml._get_v33.cache_info().currsize == (1 if args.mode == 'v35' else 0),
                'Unexpected V33/V35 load state')
    report = {
        'mode': args.mode, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                        'processor': platform.processor(), 'logical_cpus': os.cpu_count(),
                        'torch': torch.__version__, 'torch_threads': torch.get_num_threads(),
                        'torch_interop_threads': torch.get_num_interop_threads(),
                        'opencv': cv2.__version__, 'opencv_threads': cv2.getNumThreads(),
                        'scipy': __import__('importlib.metadata', fromlist=['version']).version('scipy'),
                        'cuda_available': torch.cuda.is_available(), 'inference_device': 'cpu'},
        'input': {'video': args.video.name, 'video_sha256': sha256_file(args.video),
                  'video_info': video.model_dump(), 'analysis_fps': settings.analysis_fps,
                  'crop_sha256': h.hexdigest(), 'crop_locations': locations,
                  'crop_shapes': [list(c.shape) for c in crops]},
        'classifier_sha256': V35_SHA if args.mode == 'v35' else HEAD_SHA if args.mode == 'an36' else None,
        'pair_sha256': PAIR_SHA if args.mode == 'an36' else None,
        'model_implementation': 'app.ml.predict (integrated)',
        'app_ml_an36_sha256': sha256_file(repo / 'app/ml_an36.py'),
        'app_source_sha256': {str(p.relative_to(repo)).replace(os.sep, '/'): sha256_file(p)
                              for p in sorted((repo / 'app').rglob('*.py'))},
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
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


def compare_main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    args = ap.parse_args()
    modes = ('original', 'v35', 'an36')
    reports = {m: json.loads((args.directory / f'benchmark-{m}.json').read_text(encoding='utf-8-sig')) for m in modes}
    base = reports['original']
    for m, r in reports.items():
        require(r['mode'] == m, f'Incorrect mode: {m}')
        for field in ('environment', 'input', 'protocol', 'app_ml_sha256', 'benchmark_sha256', 'app_ml_an36_sha256', 'app_source_sha256', 'git_head', 'model_implementation'):
            require(r[field] == base[field], f'Inconsistent {field}: {m}')
        for key in ('1', '4'):
            require(r['ml'][key]['calls'] == r['protocol']['timed_calls_per_batch'] and r['ml'][key]['units_processed'] == int(key)*r['ml'][key]['calls'], f'Bad ML counts: {m}')
        geom = [(x['frames'], x['faces'], x['geometry_sha256']) for x in r['video_runs']]
        require(geom == [(x['frames'], x['faces'], x['geometry_sha256']) for x in base['video_runs']], f'Video inputs differ: {m}')
    require(base['model_implementation'] == 'app.ml.predict (integrated)', 'Not an integrated benchmark')
    require(reports['v35']['classifier_sha256'] != reports['an36']['classifier_sha256'] and reports['an36']['pair_sha256'], 'Candidate identity not distinct')
    print('PASS: same environment, input crops, protocol, video geometry and coverage')
    print('Historical crop hash reproduced:', base['input']['crop_sha256'] == base['reference_crop_sha256'])
    def ml(b,k): return lambda r: r['ml'][b][k]
    def vid(k): return lambda r: r['video_summary'][k]
    metrics = [
        ('First predict incl. model load (s)', lambda r: r['first_predict_including_model_load']['wall_seconds']),
        ('Batch 1 mean (ms)', ml('1','mean_call_ms')), ('Batch 1 median (ms)', ml('1','median_call_ms')),
        ('Batch 1 P95 (ms)', ml('1','p95_call_ms_nearest_rank')), ('Batch 1 faces/s', ml('1','units_per_second')),
        ('Batch 4 mean (ms)', ml('4','mean_call_ms')), ('Batch 4 median (ms)', ml('4','median_call_ms')),
        ('Batch 4 P95 (ms)', ml('4','p95_call_ms_nearest_rank')), ('Batch 4 faces/s', ml('4','units_per_second')),
        ('Video mean (s)', lambda r: r['video_summary']['mean_call_ms']/1000),
        ('Video frames/s', vid('units_per_second')), ('Video CPU (%)', vid('cpu_percent_of_logical_capacity')),
        ('Video CPU time total (s)', vid('cpu_seconds_python_process')),
        ('Peak process RAM (MiB)', lambda r: r['process_lifetime_peak_rss_mib']),
        ('Source duration/wall ratio', vid('source_duration_to_wall_ratio')),
    ]
    lines=['| Metric | Original | V35 | AN36 | AN36 vs V35 (%) |','|---|---:|---:|---:|---:|']
    for label, fn in metrics:
        a,b,c = (fn(reports[m]) for m in modes)
        change = f'{100*(c/b-1):+.2f}' if b else 'n/a'
        lines.append(f'| {label} | {a:.2f} | {b:.2f} | {c:.2f} | {change} |')
    lines.append('')
    for m in modes:
        r=reports[m];run=r['video_runs'][0]
        lines.append(f'{m}: {run["frames"]} frames, {run["faces"]} faces; prediction counts: {run["emotion_counts"]}')
    output='\n'.join(lines)+'\n'
    print(output)
    (args.directory / 'comparison.md').write_text(output,encoding='utf-8')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--compare':
        del sys.argv[1]
        compare_main()
    else:
        main()
