"""Reproducible CPU benchmark for the public predict contract and file pipeline.
Run from repo root: python -m scripts.benchmark_ml --help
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['original', 'v35'], required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--calls', type=int, default=24)
    parser.add_argument('--video-repeats', type=int, default=3)
    args = parser.parse_args()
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
    from app.ml import predict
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
        'classifier_sha256': sha256_file(args.weights) if args.mode == 'v35' else None,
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
            video_runs.append({'wall_seconds': wall, 'cpu_seconds_python_process': cpu,
                               'frames': n_frames, 'faces': n_faces,
                               'frames_per_second': n_frames / wall,
                               'process_lifetime_peak_rss_mib': peak_rss_bytes() / 1048576})
            print(f'{args.mode}: video {i+1}/{args.video_repeats}: {wall:.2f}s, {n_frames} frames, {n_faces} faces', flush=True)
    if len({(r['frames'], r['faces']) for r in video_runs}) != 1:
        raise RuntimeError('Inconsistent video frame or face counts')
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
