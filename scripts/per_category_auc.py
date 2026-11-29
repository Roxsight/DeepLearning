import argparse
import csv

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

CODES = {'AFVR': 'audio-only fake', 'ARVF': 'video-only fake', 'AFVF': 'audio+video fake'}


def eer(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    args = p.parse_args()

    print('%-45s %-18s %8s %8s %8s' % ('file', 'fake type', 'n_fake', 'AUC', 'EER'))
    for path in args.files:
        rows = list(csv.DictReader(open(path)))
        real = [float(r['score']) for r in rows if r['category'] == 'ARVR']
        for code, name in CODES.items():
            fake = [float(r['score']) for r in rows if r['category'] == code]
            if not fake or not real:
                continue
            y = [0] * len(real) + [1] * len(fake)
            s = real + fake
            print('%-45s %-18s %8d %8.4f %8.4f' % (path.split('/')[-1], name, len(fake), roc_auc_score(y, s), eer(y, s)))


if __name__ == '__main__':
    main()
