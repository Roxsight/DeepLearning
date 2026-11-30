import argparse
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LINE = re.compile(r'epoch (\d+)/(\d+) cls ([\d.]+) cons ([\d.]+) mil ([\d.]+) \| val auc ([\d.]+) acc ([\d.]+)')


def read_log(path):
    rows = []
    with open(path, errors='ignore') as f:
        for line in f:
            m = LINE.search(line)
            if m:
                e, _, cls, cons, mil, auc, acc = m.groups()
                rows.append((int(e), float(cls), float(cons), float(mil), float(auc), float(acc)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('logs', nargs='+')
    p.add_argument('--out', default='docs/figures/training_curves.png')
    args = p.parse_args()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    found = 0
    for path in args.logs:
        rows = read_log(path)
        if not rows:
            print('no epoch lines in', path)
            continue
        found += 1
        name = os.path.splitext(os.path.basename(path))[0]
        ep = [r[0] for r in rows]
        ax1.plot(ep, [r[1] for r in rows], marker='o', label=name)
        ax2.plot(ep, [r[4] for r in rows], marker='o', label=name)
        print('%-28s epochs %d  last train cls %.4f  best val auc %.4f' % (name, len(rows), rows[-1][1], max(r[4] for r in rows)))
    if not found:
        return
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training classification loss')
    ax1.set_yscale('log')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation AUC')
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print('saved', args.out)


if __name__ == '__main__':
    main()
