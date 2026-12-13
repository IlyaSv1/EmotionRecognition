"""Run checks sequentially, preserving commands, raw logs, exit codes and timestamps."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from windows_handoff.validate import ROOT, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['tests', 'benchmarks', 'regressions', 'confirmation'])
    args = parser.parse_args()
    out = Path((ROOT / '.runtime/validation-output.txt').read_text(encoding='utf-8-sig').strip())
    os.chdir(ROOT)
    os.environ.update(PIP_CACHE_DIR=str(ROOT / '.cache/pip'), TORCH_HOME=str(ROOT / '.cache/torch'),
                      XDG_CACHE_HOME=str(ROOT / '.cache'), TEMP=str(ROOT / '.cache/tmp'),
                      TMP=str(ROOT / '.cache/tmp'), EMOTION_DEVICE='cuda')
    os.environ.pop('PYTHONUTF8', None)
    os.environ.pop('EMOTION_ML_V33_WEIGHTS', None)
    os.environ.pop('EMOTION_ML_V35', None)
    os.environ.pop('EMOTION_ML_AN36_HEAD', None)
    os.environ.pop('EMOTION_ML_AN36_PAIR', None)
    if args.phase == 'tests':
        commands = [('versions', ['-c', 'import sys,locale; print(sys.version); print(locale.getencoding(),sys.flags.utf8_mode)']),
                    ('pip-check', ['-m', 'pip', 'check']), ('pip-freeze', ['-m', 'pip', 'freeze']),
                    ('pytest-original', ['-m', 'pytest', '--basetemp', str(out / 'pytest-tmp')]),
                    ('preflight', ['-m', 'windows_handoff.validate', 'preflight', '--output', str(out / 'preflight.json')])]
    elif args.phase == 'benchmarks':
        cases = [('cold', '--count 1 --duration 12 --warmup 0 --fps 2 --batch 1 --detector 0'),
                 ('baseline', '--batch 1 --detector 0'), ('batch', '--batch 8 --detector 0'),
                 ('optimized-mixed', '--batch 8 --detector 640'),
                 ('optimized-all-faces', '--batch 8 --detector 640 --all-faces'),
                 ('operating-all-faces', '--batch 8 --detector 640 --all-faces --fps 3'),
                 ('delayed-cold', '--count 1 --duration 12 --warmup 0 --delay 35 --fps 2')]
        commands = [(name, ['-m', 'windows_handoff.validate', 'bench', *options.split(), '--output', str(out / name)])
                    for name, options in cases]
    elif args.phase == 'confirmation':
        cases = [('confirmation-all-faces-120s', '--batch 8 --detector 640 --all-faces --fps 3 --duration 120'),
                 ('target2-all-faces', '--batch 8 --detector 640 --all-faces --fps 2')]
        commands = [(name, ['-m', 'windows_handoff.validate', 'bench', *options.split(), '--output', str(out / name)])
                    for name, options in cases]
    else:
        commands = [(name, ['-m', 'windows_handoff.regressions', name, '--output', str(out / name)])
                    for name in ('file', 'quality', 'faults', 'rtsp')]
    records = []
    for name, argv in commands:
        command = [sys.executable, *argv]
        record = dict(name=name, argv=command, started_at=datetime.now().astimezone().isoformat(),
                      environment={k: v for k, v in os.environ.items() if k.startswith('EMOTION_') or k in
                                   ('PIP_CACHE_DIR', 'TORCH_HOME', 'XDG_CACHE_HOME', 'TEMP', 'TMP', 'PYTHONUTF8')})
        print('Starting', name, flush=True)
        start = time.monotonic()
        with (out / f'{name}.log').open('wb') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        record.update(exit_code=result.returncode, seconds=time.monotonic() - start)
        records.append(record)
        save(out / f'{args.phase}-commands.json', records)
        print('Finished', name, 'exit', result.returncode, flush=True)
        if result.returncode and args.phase == 'tests':
            return result.returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
