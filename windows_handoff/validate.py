"""Run from the project root: python -m windows_handoff.validate --help.

This wrapper changes only the model cache path. All analysis uses the real API,
YuNet, original EmotiEffLib model and standard source_load CLI.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SHA = 'e687fd9e7bee45486c7325f11222740f841c3bebac531badb903a50e82b9ac0f'
WEIGHT_URL = 'https://github.com/sb-ai-lab/EmotiEffLib/raw/refs/heads/main/models/affectnet_emotions/enet_b2_7.pt'


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def weights():
    path = Path(os.environ.get('HANDOFF_WEIGHTS', str(ROOT / '.cache/emotiefflib/enet_b2_7.pt'))).resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix('.download')
        urllib.request.urlretrieve(WEIGHT_URL, partial)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != WEIGHT_SHA:
            partial.unlink()
            raise RuntimeError('Downloaded original model SHA-256 mismatch')
        partial.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHT_SHA:
        raise RuntimeError('Original model SHA-256 mismatch')
    return path


def predict_callback(delay=0):
    from unittest.mock import patch
    from app.inference import model_predict
    model_path = weights()
    first = True

    def predict(faces):
        nonlocal first
        if first:
            first = False
            time.sleep(delay)
        # Only relocate the original weights; no fake predictions / fallback.
        with patch('emotiefflib.facial_analysis.get_model_path_torch', return_value=str(model_path)):
            return model_predict(faces)
    return predict


def preflight(output):
    import cv2
    import psutil
    import torch
    import torchvision
    from app.video import FaceDetector
    info = dict(platform=platform.platform(), python=sys.version, cpu=platform.processor(),
                ram_bytes=psutil.virtual_memory().total, torch=torch.__version__,
                torchvision=torchvision.__version__, cuda_runtime=torch.version.cuda,
                cuda_available=torch.cuda.is_available(), device=os.environ['EMOTION_DEVICE'],
                original_model_sha256=WEIGHT_SHA)
    try:
        smi = subprocess.run(['nvidia-smi'], capture_output=True, timeout=15)
        info['nvidia_smi'] = smi.stdout.decode(errors='replace')
    except (OSError, subprocess.TimeoutExpired) as e:
        info['nvidia_smi_error'] = type(e).__name__
    save(output, info)
    if os.environ['EMOTION_DEVICE'] == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; see preflight.json. No CPU fallback.')
        info.update(gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
                    compiled_architectures=torch.cuda.get_arch_list())
        # Actually execute on the selected GPU before loading the real model.
        x = torch.ones((32, 32), device='cuda')
        assert (x @ x).sum().item() == 32768
    detector = FaceDetector()
    info['detector_score_threshold'] = detector.score_threshold
    cap = cv2.VideoCapture(str(ROOT / 'testdata/raw/mixkit/mixkit_happy_007.mp4'))
    found = []
    try:
        for _ in range(150):
            ok, frame = cap.read()
            if not ok:
                break
            found = detector.detect(frame)
            if found:
                break
    finally:
        cap.release()
    if not found:
        raise RuntimeError('No real face found in bundled happy video')
    result = predict_callback()([face for _, face in found])
    from app.ml import _get_model
    info.update(model_device=str(next(_get_model().model.parameters()).device),
                real_faces=len(found), real_prediction=repr(result), success=True)
    if os.environ['EMOTION_DEVICE'] == 'cuda' and not info['model_device'].startswith('cuda'):
        raise RuntimeError('Real model did not move to CUDA')
    save(output, info)
    print('Real model preflight passed:', info['model_device'])


def wait(predicate, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.2)
    raise TimeoutError('Timed out waiting for the owned server or source')


def monitor(pid, output, stop):
    import psutil
    process = psutil.Process(pid)
    tracked = {}
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['elapsed_s', 'process_tree_cpu_percent', 'process_tree_rss_bytes',
                         'gpu0_util_percent', 'gpu0_memory_used_mib', 'gpu0_memory_total_mib'])
        started = time.monotonic()
        while not stop.is_set():
            rss = cpu = 0
            try:
                for p in [process, *process.children(recursive=True)]:
                    try:
                        if p.pid not in tracked:
                            tracked[p.pid] = p
                            p.cpu_percent()
                        rss += p.memory_info().rss
                        cpu += tracked[p.pid].cpu_percent()
                    except psutil.Error:
                        pass
            except psutil.Error:
                break
            gpu = ['', '', '']
            try:
                r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                                    '--format=csv,noheader,nounits', '--id=0'],
                                   capture_output=True, timeout=3)
                if r.returncode == 0:
                    gpu = [v.strip() for v in r.stdout.decode().splitlines()[0].split(',')]
            except (OSError, subprocess.TimeoutExpired, IndexError):
                pass
            writer.writerow([round(time.monotonic() - started, 3), cpu, rss, *gpu])
            f.flush()
            stop.wait(1)


def cleanup(client):
    from scripts.source_load import request
    deadline = time.monotonic() + 65
    while time.monotonic() < deadline:
        items = request(client, 'GET', '/api/sources')['items']
        if not items:
            return
        for source in items:
            path = '/api/sources/' + source['source_id']
            if source['state'] == 'stopped':
                client.delete(path)
            else:
                client.post(path + '/stop')
        time.sleep(1)
    raise RuntimeError('Owned server still contains sources after cleanup; inspect remaining files')


def benchmark(args):
    import httpx
    from scripts.source_load import profiles, request
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, EMOTION_STREAM_BATCH=str(args.batch),
               EMOTION_DETECTOR_MAX_SIDE=str(args.detector), EMOTION_STREAM_FPS=str(args.fps),
               EMOTION_TORCH_THREADS=str(args.threads),
               EMOTION_DETECTOR_SCORE_THRESHOLD=os.environ.get('EMOTION_DETECTOR_SCORE_THRESHOLD', '0.9'))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    stop = threading.Event()
    with (out / 'server.log').open('wb') as log:
        server = subprocess.Popen([sys.executable, '-m', 'windows_handoff.validate', 'serve',
                                   '--port', str(port), '--output', str(out / 'server-storage'),
                                   '--delay', str(args.delay)], cwd=ROOT, env=env,
                                  stdout=log, stderr=subprocess.STDOUT)
        sampler = threading.Thread(target=monitor, args=(server.pid, out / 'resources.csv', stop), daemon=True)
        sampler.start()
        try:
            with httpx.Client(base_url=f'http://127.0.0.1:{port}', trust_env=False, timeout=30) as c:
                def healthy():
                    if server.poll() is not None:
                        raise RuntimeError('Owned server exited; see server.log')
                    try:
                        return c.get('/api/health').status_code == 200
                    except httpx.HTTPError:
                        return False
                wait(healthy)
                config = ROOT / ('docs/examples/mvp/load-all-faces.json' if args.all_faces
                                 else 'docs/examples/mvp/load-config.json')
                if args.warmup > 0:
                    profile = next(profiles(config))
                    with profile['file'].open('rb') as f:
                        video = request(c, 'POST', '/api/videos', files={'file': (profile['file'].name, f, 'video/mp4')})
                    source = request(c, 'POST', '/api/sources', json={'name': 'Warmup', 'kind': 'video', 'video_id': video['video_id']})
                    path = '/api/sources/' + source['source_id']
                    request(c, 'POST', path + '/start')
                    def warmed():
                        current = request(c, 'GET', path)
                        if current['state'] == 'failed':
                            raise RuntimeError(current['error'])
                        result = current['latest_result']
                        return result and result['faces']
                    wait(warmed, 180)
                    cleanup(c)
                command = [sys.executable, '-m', 'scripts.source_load', '--base-url', str(c.base_url),
                           '--config', str(config), '--count', str(args.count),
                           '--duration', str(args.duration), '--interval', '1',
                           '--cleanup-timeout', '60', '--output', str(out / 'load')]
                if args.warmup > 0:
                    command += ['--warmup-timeout', str(args.warmup)]
                save(out / 'command.json', {'argv': command, 'environment': {k: v for k, v in env.items()
                     if k in ('EMOTION_DEVICE', 'EMOTION_STREAM_BATCH', 'EMOTION_DETECTOR_MAX_SIDE',
                              'EMOTION_STREAM_FPS', 'EMOTION_TORCH_THREADS', 'EMOTION_DETECTOR_SCORE_THRESHOLD')}, 'first_call_delay_s': args.delay})
                with (out / 'cli.log').open('wb') as cli_log:
                    cli = subprocess.run(command, cwd=ROOT, env=env, stdout=cli_log,
                                         stderr=subprocess.STDOUT, timeout=args.duration + args.warmup + 240)
                remaining = request(c, 'GET', '/api/sources')['items']
                save(out / 'remaining-after-cli.json', remaining)
                report = json.loads((out / 'load/metrics.json').read_text(encoding='utf-8'))
                first, last = {}, {}
                for row in report['samples']:
                    first.setdefault(row['source_id'], row)
                    last[row['source_id']] = row
                rows = []
                for sid, row in last.items():
                    initial = first[sid]
                    seconds = row['elapsed_s'] - initial['elapsed_s']
                    frames = row['processed_frames'] - initial['processed_frames']
                    rows.append(dict(source_id=sid, measured_seconds=seconds, frames=frames,
                                     fps=frames / seconds if seconds > 0 else None,
                                     dropped=row['dropped_frames'] - initial['dropped_frames'],
                                     final_stale=row['stale'], state=row['state'], error_code=row.get('error_code')))
                save(out / 'summary.json', dict(cli_exit=cli.returncode, requested_count=args.count,
                     sources_observed=len(last), sources_with_results=sum(r['processed_frames'] > 0 for r in last.values()),
                     remaining_after_cli=len(remaining), per_source=rows,
                     operation_errors=[op for op in report['operations'] if op['outcome'] == 'error']))
                cleanup(c)
                save(out / 'remaining-after-retry.json', request(c, 'GET', '/api/sources')['items'])
                print('Benchmark saved:', out, 'CLI exit:', cli.returncode)
                return cli.returncode
        except BaseException as error:
            save(out / 'runner-error.json', {'type': type(error).__name__, 'message': str(error)})
            if server.poll() is None:
                try:
                    with httpx.Client(base_url=f'http://127.0.0.1:{port}', trust_env=False, timeout=30) as c:
                        save(out / 'remaining-on-error.json', request(c, 'GET', '/api/sources')['items'])
                        cleanup(c)
                        save(out / 'remaining-after-error-cleanup.json', request(c, 'GET', '/api/sources')['items'])
                except Exception as cleanup_error:
                    save(out / 'cleanup-error.json', {'type': type(cleanup_error).__name__, 'message': str(cleanup_error)})
            raise
        finally:
            stop.set()
            sampler.join(timeout=5)
            # This PID was created by this helper; never terminate an existing user's server.
            import psutil
            try:
                children = psutil.Process(server.pid).children(recursive=True)
            except psutil.Error:
                children = []
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            for child in children:
                try:
                    child.terminate()
                except psutil.Error:
                    pass
            _, alive = psutil.wait_procs(children, timeout=5)
            for child in alive:
                try:
                    child.kill()
                except psutil.Error:
                    pass
            _, still_alive = psutil.wait_procs(alive, timeout=5)
            save(out / 'owned-process-cleanup.json', dict(server_pid=server.pid,
                 server_exit_code=server.returncode, decoder_pids=[p.pid for p in children],
                 alive_after_cleanup=[p.pid for p in still_alive]))


def main():
    os.chdir(ROOT)
    os.environ.setdefault('EMOTION_DEVICE', 'cuda')
    os.environ.setdefault('EMOTION_TORCH_THREADS', '1')
    os.environ.pop('EMOTION_ML_V33_WEIGHTS', None)
    os.environ.pop('EMOTION_ML_V35', None)
    os.environ.pop('EMOTION_ML_AN36_HEAD', None)
    os.environ.pop('EMOTION_ML_AN36_PAIR', None)
    os.environ['TORCH_HOME'] = str(ROOT / '.cache/torch')
    os.environ['XDG_CACHE_HOME'] = str(ROOT / '.cache')
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pre = sub.add_parser('preflight')
    pre.add_argument('--output', type=Path, default=ROOT / '.runtime/windows-preflight.json')
    serve = sub.add_parser('serve')
    serve.add_argument('--port', type=int, required=True)
    serve.add_argument('--delay', type=float, default=0)
    serve.add_argument('--output', type=Path, required=True)
    bench = sub.add_parser('bench')
    bench.add_argument('--output', type=Path, required=True, help='New directory for this case')
    bench.add_argument('--count', type=int, choices=[1, 5, 10, 20], default=20)
    bench.add_argument('--duration', type=float, default=60)
    bench.add_argument('--warmup', type=float, default=60, help='0 for a cold test')
    bench.add_argument('--delay', type=float, default=0, help='First real model call delay for cleanup regression')
    bench.add_argument('--fps', type=float, default=6)
    bench.add_argument('--batch', type=int, default=8)
    bench.add_argument('--detector', type=int, default=640)
    bench.add_argument('--threads', type=int, default=1)
    bench.add_argument('--all-faces', action='store_true')
    args = parser.parse_args()
    if args.command == 'preflight':
        preflight(args.output.resolve())
    elif args.command == 'serve':
        import uvicorn
        from app.main import create_app
        from app.config import Settings
        uvicorn.run(create_app(settings=Settings(storage_dir=args.output.resolve()),
                               predict=predict_callback(args.delay)),
                    host='127.0.0.1', port=args.port, access_log=False, log_level='info')
    else:
        return benchmark(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
