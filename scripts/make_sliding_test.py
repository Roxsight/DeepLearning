import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--splits', default='splits/splits.json')
    p.add_argument('--metadata', required=True)
    p.add_argument('--out', default='splits_sliding')
    p.add_argument('--seconds', type=float, default=2.0)
    p.add_argument('--stride', type=float, default=1.0)
    p.add_argument('--max-windows', type=int, default=20)
    args = p.parse_args()

    with open(args.splits) as f:
        payload = json.load(f)
    with open(args.metadata) as f:
        meta = json.load(f)
    if isinstance(meta, dict):
        meta = list(meta.values())
    duration = {m['file']: float(m.get('duration', 0) or 0) for m in meta}

    rows = []
    out = {'dataset': 'LAV-DF sliding test', 'train': [], 'val': [], 'test': [], 'samples': {}}
    for sid in payload['test']:
        s = payload['samples'][sid]
        dur = duration.get(s['relative_path'], 0.0)
        last = max(0.0, dur - args.seconds)
        starts = []
        t = 0.0
        while t <= last + 1e-6 and len(starts) < args.max_windows:
            starts.append(round(t, 3))
            t += args.stride
        if last - starts[-1] > 0.25 and len(starts) < args.max_windows:
            starts.append(round(last, 3))
        for k, start in enumerate(starts):
            wid = '%s_w%02d' % (sid, k)
            row = {
                'sample_id': wid,
                'relative_path': s['relative_path'],
                'label': s['label'],
                'category': s['category'],
                'group_id': s.get('group_id', 'test'),
                'start': '%.3f' % start,
            }
            rows.append(row)
            out['test'].append(wid)
            out['samples'][wid] = row

    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / 'manifest.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(Path(args.out) / 'splits.json', 'w') as f:
        json.dump(out, f, indent=2)
    print('%d videos -> %d windows' % (len(payload['test']), len(rows)))


if __name__ == '__main__':
    main()
