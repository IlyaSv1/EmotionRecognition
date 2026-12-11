"""Compare three benchmark reports; refuse inconsistent inputs and protocol."""
import argparse
import json
from pathlib import Path


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    args = ap.parse_args()
    modes = ('original', 'v35', 'an36')
    reports = {m: json.loads((args.directory / f'benchmark-{m}.json').read_text(encoding='utf-8-sig')) for m in modes}
    base = reports['original']
    for m, r in reports.items():
        require(r['mode'] == m, f'Incorrect mode: {m}')
        for field in ('environment', 'input', 'protocol', 'app_ml_sha256', 'benchmark_sha256'):
            require(r[field] == base[field], f'Inconsistent {field}: {m}')
        for key in ('1', '4'):
            require(r['ml'][key]['calls'] == r['protocol']['timed_calls_per_batch'] and r['ml'][key]['units_processed'] == int(key)*r['ml'][key]['calls'], f'Bad ML counts: {m}')
        geom = [(x['frames'], x['faces'], x['geometry_sha256']) for x in r['video_runs']]
        require(geom == [(x['frames'], x['faces'], x['geometry_sha256']) for x in base['video_runs']], f'Video inputs differ: {m}')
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
    main()
