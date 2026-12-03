"""Derive per-source and timing summaries from saved raw samples (never total FPS / N)."""
import csv
import json
from pathlib import Path
import statistics

from windows_handoff.validate import ROOT, save


def percentile(values, fraction):
    values = sorted(float(v) for v in values if v is not None)
    if not values:
        return None
    index = (len(values) - 1) * fraction
    low = int(index)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (index - low)


def summarize(out):
    cases = []
    all_sources = []
    for path in sorted(out.glob('*/summary.json')):
        summary = json.loads(path.read_text(encoding='utf-8'))
        raw = json.loads((path.parent / 'load/metrics.json').read_text(encoding='utf-8'))
        command = json.loads((path.parent / 'command.json').read_text(encoding='utf-8'))
        groups = {}
        unique = {}
        for sample in raw['samples']:
            groups.setdefault(sample['source_id'], []).append(sample)
            if sample['sequence'] is not None:
                unique.setdefault((sample['source_id'], sample['run_id'], sample['sequence']), sample)
        for row in summary['per_source']:
            samples = groups[row['source_id']]
            windows = []
            begin = samples[0]
            for sample in samples[1:]:
                seconds = sample['elapsed_s'] - begin['elapsed_s']
                if seconds >= 9.9:
                    windows.append((sample['processed_frames'] - begin['processed_frames']) / seconds)
                    begin = sample
            data = dict(case=path.parent.name, name=samples[0]['name'], **row,
                        ten_second_min_fps=min(windows) if windows else None,
                        sample_stale_count=sum(r['stale'] for r in samples),
                        sample_error_count=sum(r['error_code'] is not None for r in samples))
            all_sources.append(data)
        fps = [r['fps'] for r in summary['per_source'] if r['fps'] is not None]
        timings = {}
        for key in ('processing_latency_ms', 'decode_ms', 'queue_wait_ms', 'detection_ms', 'predict_wait_ms',
                    'inference_ms', 'preview_ms', 'batch_wait_ms', 'inference_batch_size'):
            values = [r.get(key) for r in unique.values()]
            timings[key] = dict(p50=percentile(values, .5), p95=percentile(values, .95))
        with (path.parent / 'resources.csv').open(encoding='utf-8', newline='') as f:
            resources = list(csv.DictReader(f))
        peaks = {key: max((float(r[key]) for r in resources if r[key]), default=None)
                 for key in ('process_tree_cpu_percent', 'process_tree_rss_bytes', 'gpu0_util_percent', 'gpu0_memory_used_mib')}
        cases.append(dict(case=path.parent.name, settings=command, cli_exit=summary['cli_exit'],
                          count=summary['sources_observed'], results=summary['sources_with_results'],
                          min_fps=min(fps) if fps else None, median_fps=statistics.median(fps) if fps else None,
                          max_fps=max(fps) if fps else None, sources_ge2=sum(v >= 2 for v in fps),
                          drops=sum(r['dropped'] for r in summary['per_source']),
                          final_stale=sum(r['final_stale'] for r in summary['per_source']),
                          stale_samples=sum(r['stale'] for r in raw['samples']),
                          errors=summary['operation_errors'], timings=timings, resource_peaks=peaks,
                          remaining_cli=json.loads((path.parent / 'remaining-after-cli.json').read_text(encoding='utf-8')),
                          remaining_retry=json.loads((path.parent / 'remaining-after-retry.json').read_text(encoding='utf-8'))))
    save(out / 'all-cases.json', cases)
    if all_sources:
        with (out / 'per-source.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(all_sources[0]))
            writer.writeheader()
            writer.writerows(all_sources)
    return cases


if __name__ == '__main__':
    out = Path((ROOT / '.runtime/validation-output.txt').read_text(encoding='utf-8-sig').strip())
    for case in summarize(out):
        print(case['case'], case['count'], case['min_fps'], case['median_fps'], case['max_fps'], '>=2:', case['sources_ge2'])
