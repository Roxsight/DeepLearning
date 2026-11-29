import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--splits', default='splits/splits.json')
    p.add_argument('--out', default='splits_unseen')
    p.add_argument('--train-cats', nargs='+', default=['RealVideo-RealAudio', 'FakeVideo-RealAudio'])
    args = p.parse_args()

    with open(args.splits) as f:
        payload = json.load(f)
    samples = payload['samples']
    keep = set(args.train_cats)
    out = {
        'dataset': payload.get('dataset', '') + ' unseen-manipulation',
        'train_categories': sorted(keep),
        'train': [s for s in payload['train'] if samples[s]['category'] in keep],
        'val': [s for s in payload['val'] if samples[s]['category'] in keep],
        'test': list(payload['test']),
        'samples': samples,
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / 'splits.json', 'w') as f:
        json.dump(out, f, indent=2)
    for split in ['train', 'val', 'test']:
        print(split, len(out[split]), dict(Counter(samples[s]['category'] for s in out[split])))


if __name__ == '__main__':
    main()
