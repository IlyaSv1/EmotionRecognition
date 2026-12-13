"""Compare a new application video replay with the frozen AN36 replay.
No inference or modifications to the repository. Job IDs are ignored.
"""
import argparse
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def index_frames(doc):
    out = {}
    for frame in doc['frames']:
        t = frame['timestamp_ms']
        require(t not in out, f'Duplicate timestamp {t}')
        boxes = {}
        for face in frame['faces']:
            box = tuple(face['bbox'])
            require(len(box) == 4 and box not in boxes, f'Invalid or duplicate bbox at {t}: {box}')
            c = float(face['confidence'])
            require(math.isfinite(c) and 0 <= c <= 1, f'Invalid confidence at {t}: {c}')
            require(face['emotion'] in ('angry','disgust','fear','happy','neutral','sad','surprise'), f'Invalid class at {t}')
            boxes[box] = (face['emotion'], c)
        out[t] = boxes
    return out


def compare(reference, actual, tol):
    ref_files = {p.name: p for p in reference.glob('utemo_*.json')}
    new_files = {p.name: p for p in actual.glob('utemo_*.json')}
    require(len(ref_files) == 9, f'Expected 9 frozen videos; found {len(ref_files)}')
    require(ref_files.keys() == new_files.keys(), f'Video sets differ: missing={sorted(ref_files.keys()-new_files.keys())}; extra={sorted(new_files.keys()-ref_files.keys())}')
    result = dict(videos=9, reference_frames=0, actual_frames=0, reference_faces=0,
                  actual_faces=0, matched_faces=0, same_classes=0, max_abs_confidence_delta=0.0,
                  confidence_atol=tol, differences=[], per_video=[])
    for name in sorted(ref_files):
        ref, new = load(ref_files[name]), load(new_files[name])
        errors = []
        for k in ('schema_version', 'analysis_mode', 'video', 'analysis_fps'):
            if ref[k] != new[k]:
                errors.append(dict(kind='metadata', field=k, reference=ref[k], actual=new[k]))
        a, b = index_frames(ref), index_frames(new)
        if a.keys() != b.keys():
            errors.append(dict(kind='timestamps', missing=sorted(a.keys()-b.keys()), extra=sorted(b.keys()-a.keys())))
        matched = same = 0
        max_delta = 0.0
        for t in sorted(a.keys() & b.keys()):
            x, y = a[t], b[t]
            if x.keys() != y.keys():
                errors.append(dict(kind='geometry', timestamp_ms=t, missing=sorted(x.keys()-y.keys()), extra=sorted(y.keys()-x.keys())))
            for box in sorted(x.keys() & y.keys()):
                e1,c1=x[box]; e2,c2=y[box]
                delta=abs(c1-c2); matched+=1; same+=int(e1==e2); max_delta=max(max_delta,delta)
                if e1!=e2 or delta>tol:
                    errors.append(dict(kind='prediction', timestamp_ms=t, bbox=box, reference=x[box], actual=y[box], abs_delta=delta))
        n_ref=sum(map(len,a.values())); n_new=sum(map(len,b.values()))
        result['reference_frames']+=len(a); result['actual_frames']+=len(b)
        result['reference_faces']+=n_ref; result['actual_faces']+=n_new
        result['matched_faces']+=matched; result['same_classes']+=same
        result['max_abs_confidence_delta']=max(result['max_abs_confidence_delta'],max_delta)
        result['differences'].extend(dict(video=name, **e) for e in errors)
        result['per_video'].append(dict(video=name, reference_faces=n_ref, actual_faces=n_new, matched_faces=matched, same_classes=same, max_abs_confidence_delta=max_delta, differences=len(errors)))
        print(f'{name}: matched {matched}/{n_ref}, same classes {same}/{matched}, max delta={max_delta:.3g}, differences={len(errors)}')
    require((result['reference_frames'],result['reference_faces'])==(76,72), 'Frozen replay must contain 76 frames and 72 face predictions')
    result['pass'] = (not result['differences'] and result['reference_frames']==result['actual_frames'] and result['reference_faces']==result['actual_faces']==result['matched_faces']==result['same_classes'])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--actual',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--atol',type=float,default=1e-5)
    a=p.parse_args()
    require(a.reference.is_dir() and a.actual.is_dir(), 'Missing replay directory')
    require(math.isfinite(a.atol) and a.atol>=0, 'Invalid tolerance')
    require(not a.out.exists(), 'Choose a new report path')
    r=compare(a.reference,a.actual,a.atol)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8') as f: json.dump(r,f,indent=2,allow_nan=False)
    print(f"{'PASS' if r['pass'] else 'FAIL'}: {r['same_classes']}/{r['reference_faces']} identical predicted classes; {r['matched_faces']} matching face identities; max confidence delta {r['max_abs_confidence_delta']:.9g}")
    print('This is a replay-equivalence check, not classification accuracy.')
    print(f'Report: {a.out}')
    raise SystemExit(0 if r['pass'] else 1)


if __name__=='__main__': main()
