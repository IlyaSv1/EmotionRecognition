"""Additional reproducible Windows checks; real inference except explicit fault injection."""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from windows_handoff.validate import ROOT, cleanup, predict_callback, save, wait


def quality(out):
    import cv2
    from app.video import FaceDetector, sample_frames
    detectors = {side: FaceDetector(side) for side in (0, 640)}
    predict = predict_callback()
    rows = []
    for video in ('mixkit_happy_007.mp4', 'mixkit_no_people_015.mp4'):
        for index, (timestamp, frame) in enumerate(sample_frames(ROOT / 'testdata/raw/mixkit' / video, 2)):
            row = dict(video=video, timestamp_ms=timestamp, width=frame.shape[1], height=frame.shape[0])
            for side, detector in detectors.items():
                found = detector.detect(frame)
                predictions = predict([crop for _, crop in found]) if found else []
                row[str(side)] = [dict(bbox=list(box), **prediction)
                                  for (box, _), prediction in zip(found, predictions, strict=True)]
                if index in (0, 4, 8):
                    preview = frame.copy()
                    for face in row[str(side)]:
                        x1, y1, x2, y2 = face['bbox']
                        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(preview, face['emotion'], (x1, max(20, y1)), 0, .7, (0, 255, 0), 2)
                    cv2.imwrite(str(out / f'{video}-{index}-detector{side}.jpg'), preview)
            row['count_equal'] = len(row['0']) == len(row['640'])
            row['labels_equal'] = [f['emotion'] for f in row['0']] == [f['emotion'] for f in row['640']]
            rows.append(row)
    from app.ml import _get_model
    save(out / 'quality.json', dict(model_device=str(next(_get_model().model.parameters()).device),
         frames=rows, count_mismatches=sum(not r['count_equal'] for r in rows),
         label_mismatches=sum(not r['labels_equal'] for r in rows)))


def faults(out):
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.config import Settings

    def injected_failure(_):
        raise RuntimeError('Explicit analysis failure injection for cleanup validation')

    app = create_app(Settings(storage_dir=out / 'server-storage'), predict=injected_failure)
    cycles = []
    with TestClient(app) as c:
        runtime = app.state.sources.runtime
        with (ROOT / 'testdata/raw/mixkit/mixkit_happy_007.mp4').open('rb') as f:
            r = c.post('/api/videos', files={'file': ('happy.mp4', f, 'video/mp4')})
        r.raise_for_status()
        video = r.json()['video_id']
        for index in range(3):
            r = c.post('/api/sources', json=dict(name=f'Injected failure {index}', kind='video', video_id=video))
            r.raise_for_status()
            path = '/api/sources/' + r.json()['source_id']
            assert c.post(path + '/start').status_code == 202
            wait(lambda: c.get(path).json()['state'] == 'failed', 60)
            failed = c.get(path).json()
            assert failed['error']['code'] == 'INFERENCE_FAILED'
            stop = c.post(path + '/stop')
            assert stop.status_code == 202
            deleted = c.delete(path)
            assert deleted.status_code == 204
            registry = c.get('/api/sources').json()
            with runtime._condition:
                internal = dict(sources=list(map(str, runtime._sources)), rotation=list(map(str, runtime._rotation)))
            children = [p.pid for p in multiprocessing.active_children() if p.name.startswith('decoder-')]
            cycles.append(dict(index=index, failed=failed, stop=stop.json(), delete_status=deleted.status_code,
                               registry=registry, runtime=internal, decoder_pids=children))
            save(out / 'fault-cycles.json', dict(injection=True, cycles=cycles))
            assert registry == {'items': []} and not internal['sources'] and not internal['rotation'] and not children


def file_api(out):
    import httpx
    from scripts.source_load import request
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, EMOTION_STREAM_FPS='3', EMOTION_STREAM_BATCH='8', EMOTION_DETECTOR_MAX_SIDE='640')
    argv = [sys.executable, '-m', 'windows_handoff.validate', 'serve', '--port', str(port),
            '--output', str(out / 'server-storage')]
    save(out / 'command.json', dict(argv=argv, environment={k: v for k, v in env.items() if k.startswith('EMOTION_')}))
    with (out / 'server.log').open('wb') as log:
        server = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f'http://127.0.0.1:{port}', trust_env=False, timeout=30) as c:
                def healthy():
                    try:
                        return c.get('/api/health').status_code == 200
                    except httpx.HTTPError:
                        return False
                wait(healthy)
                try:
                    with (ROOT / 'testdata/raw/mixkit/mixkit_happy_007.mp4').open('rb') as f:
                        video = request(c, 'POST', '/api/videos', files={'file': ('happy.mp4', f, 'video/mp4')})
                    paths = []
                    for index in range(2):
                        source = request(c, 'POST', '/api/sources', json=dict(name=f'File regression {index}', kind='video', **video))
                        path = '/api/sources/' + source['source_id']
                        paths.append(path)
                        request(c, 'POST', path + '/start')
                    wait(lambda: all((request(c, 'GET', p)['latest_result'] or {}).get('faces') for p in paths), 180)
                    before = request(c, 'GET', '/api/sources')['items']
                    job = request(c, 'POST', '/api/jobs', json=video)
                    job_path = '/api/jobs/' + job['job_id']
                    history = []
                    def done():
                        status = request(c, 'GET', job_path)
                        streams = request(c, 'GET', '/api/sources')['items']
                        history.append(dict(time=time.monotonic(), job=status, streams=streams))
                        return status if status['status'] in ('completed', 'failed') else None
                    status = wait(done, 240)
                    assert status['status'] == 'completed', status
                    result = request(c, 'GET', job_path + '/result')
                    after = request(c, 'GET', '/api/sources')['items']
                    save(out / 'file-result.json', result)
                    r = c.get(job_path + '/video')
                    r.raise_for_status()
                    (out / 'annotated.mp4').write_bytes(r.content)
                    for i, p in enumerate(paths):
                        for _ in range(10):
                            s = request(c, 'GET', p)
                            r = c.get(s['latest_result']['preview_url'])
                            if r.status_code == 200:
                                (out / f'stream-{i}.jpg').write_bytes(r.content)
                                break
                    checks = dict(completed=True, mode=result['analysis_mode'], file_fps=result['analysis_fps'],
                                  frame_count=len(result['frames']), faces=sum(len(f['faces']) for f in result['frames']),
                                  stream_fps=[s['analysis_fps'] for s in after],
                                  stream_progress=[a['stats']['processed_frames'] - b['stats']['processed_frames']
                                                   for a, b in zip(after, before, strict=True)])
                    save(out / 'file-regression.json', dict(checks=checks, before=before, after=after, history=history))
                    assert checks['mode'] == 'model' and checks['file_fps'] == 2 and checks['frame_count'] and checks['faces']
                    assert checks['stream_fps'] == [3, 3] and all(x > 0 for x in checks['stream_progress'])
                finally:
                    cleanup(c)
                    save(out / 'remaining-after-cleanup.json', request(c, 'GET', '/api/sources'))
        finally:
            server.terminate()
            server.wait(timeout=30)


def rtsp(out):
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.config import Settings
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    config = out / 'mediamtx.yml'
    config.write_text(f'logLevel: info\nrtspAddress: 127.0.0.1:{port}\nrtspTransports: [tcp]\n'
                      'rtmp: false\nhls: false\nwebrtc: false\nsrt: false\n'
                      'paths:\n  camera1:\n    source: publisher\n', encoding='utf-8')
    url = f'rtsp://127.0.0.1:{port}/camera1'
    video = ROOT / 'testdata/raw/mixkit/mixkit_happy_007.mp4'
    publisher_command = ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-re', '-stream_loop', '-1',
                         '-i', str(video), '-an', '-c:v', 'copy', '-f', 'rtsp', '-rtsp_transport', 'tcp', url]
    save(out / 'commands.json', dict(publisher=publisher_command,
                                    mediamtx=[str(ROOT / '.cache/mediamtx/mediamtx.exe'), str(config)]))
    history = []
    with (out / 'mediamtx.log').open('wb') as log, (out / 'publisher.log').open('wb') as publog:
        relay = subprocess.Popen([str(ROOT / '.cache/mediamtx/mediamtx.exe'), str(config.resolve())],
                                 stdout=log, stderr=subprocess.STDOUT)
        publisher = None
        try:
            time.sleep(2)
            assert relay.poll() is None, 'MediaMTX exited'
            publisher = subprocess.Popen(publisher_command, stdout=publog, stderr=subprocess.STDOUT)
            app = create_app(Settings(storage_dir=out / 'server-storage'), predict=predict_callback())
            with TestClient(app) as c:
                try:
                    with video.open('rb') as f:
                        uploaded = c.post('/api/videos', files={'file': ('happy.mp4', f, 'video/mp4')}).json()
                    paths = []
                    for payload in (dict(name='Local RTSP', kind='rtsp', url=url),
                                    dict(name='File neighbour', kind='video', **uploaded)):
                        r = c.post('/api/sources', json=payload)
                        r.raise_for_status()
                        path = '/api/sources/' + r.json()['source_id']
                        paths.append(path)
                        assert c.post(path + '/start').status_code == 202

                    def observe():
                        rows = [c.get(p).json() for p in paths]
                        history.append(dict(time=time.monotonic(), sources=rows))
                        save(out / 'history.json', history)
                        return rows

                    before = wait(lambda: (rows if all(r['latest_result'] for r in rows) else None)
                                  if (rows := observe()) else None, 180)
                    publisher.terminate()
                    publisher.wait(timeout=10)
                    disconnected = wait(lambda: rows if (rows := observe())[0]['state'] == 'reconnecting' else None, 40)
                    publisher = subprocess.Popen(publisher_command, stdout=publog, stderr=subprocess.STDOUT)
                    restored = wait(lambda: rows if (rows := observe())[0]['state'] == 'running'
                                    and rows[0]['latest_result']['sequence'] > before[0]['latest_result']['sequence']
                                    and rows[0]['stats']['reconnects'] > before[0]['stats']['reconnects'] else None, 60)
                    assert restored[0]['run_id'] == before[0]['run_id']
                    assert restored[1]['stats']['processed_frames'] > before[1]['stats']['processed_frames']
                    save(out / 'rtsp-result.json', dict(before=before, disconnected=disconnected, restored=restored,
                                                       physical_camera=False, local_tcp=True))
                finally:
                    cleanup(c)
                    runtime = app.state.sources.runtime
                    with runtime._condition:
                        internal = dict(sources=list(map(str, runtime._sources)), rotation=list(map(str, runtime._rotation)))
                    save(out / 'remaining-after-cleanup.json', dict(api=c.get('/api/sources').json(), runtime=internal))
        finally:
            if publisher is not None and publisher.poll() is None:
                publisher.terminate()
                publisher.wait(timeout=10)
            relay.terminate()
            relay.wait(timeout=10)


def main():
    os.chdir(ROOT)
    os.environ['EMOTION_DEVICE'] = 'cuda'
    os.environ['EMOTION_TORCH_THREADS'] = '1'
    os.environ['TORCH_HOME'] = str(ROOT / '.cache/torch')
    os.environ['XDG_CACHE_HOME'] = str(ROOT / '.cache')
    os.environ.pop('EMOTION_ML_V33_WEIGHTS', None)
    os.environ.pop('EMOTION_ML_V35', None)
    os.environ.pop('EMOTION_ML_AN36_HEAD', None)
    os.environ.pop('EMOTION_ML_AN36_PAIR', None)
    parser = argparse.ArgumentParser()
    parser.add_argument('check', choices=['quality', 'faults', 'file', 'rtsp'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        {'quality': quality, 'faults': faults, 'file': file_api, 'rtsp': rtsp}[args.check](args.output)
    except BaseException as error:
        save(args.output / 'error.json', dict(type=type(error).__name__, message=str(error)))
        raise


if __name__ == '__main__':
    main()
