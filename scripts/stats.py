import argparse
import csv
import os

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

CAT_REAL = 'ARVR'


def load(path, fake_cat=None):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if fake_cat and r['category'] not in (CAT_REAL, fake_cat):
                continue
            rows[r['video_id']] = (int(r['label']), float(r['score']))
    return rows


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def boot_ci(y, s, n_boot, rng):
    n = len(y)
    aucs = []
    eers = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(set(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], s[idx]))
        eers.append(eer(y[idx], s[idx]))
    return np.percentile(aucs, [2.5, 97.5]), np.percentile(eers, [2.5, 97.5])


def paired(a, b, n_boot, rng):
    ids = sorted(set(a) & set(b))
    y = np.array([a[i][0] for i in ids])
    sa = np.array([a[i][1] for i in ids])
    sb = np.array([b[i][1] for i in ids])
    diff = roc_auc_score(y, sa) - roc_auc_score(y, sb)
    diffs = []
    n = len(ids)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(set(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diff, lo, hi, min(p, 1.0), len(ids)


SINGLE = [
    'proposed_mil_s0_test', 'proposed_mil_s1_test', 'proposed_mil_s2_test',
    'proposed_mil_slidemax_s0_test', 'proposed_mil_slidemax_s1_test', 'proposed_mil_slidemax_s2_test',
    'proposed_s0_test', 'proposed_slidemax_s0_test',
    'no_gate_mil_s0_test', 'no_cons_mil_s0_test',
    'no_gate_mil_slidemax_s0_test', 'no_cons_mil_slidemax_s0_test',
    'avh_align_s0_test',
    'aasist_s0_test', 'avacl_s0_test', 'mrdf_s0_test',
    'aasist_slidemax_s0_test', 'avacl_slidemax_s0_test', 'mrdf_slidemax_s0_test',
]

PAIRS = [
    ('proposed_mil_s0_test', 'no_gate_mil_s0_test', None),
    ('proposed_mil_s0_test', 'no_cons_mil_s0_test', None),
    ('proposed_mil_s0_test', 'proposed_s0_test', None),
    ('proposed_mil_slidemax_s0_test', 'no_gate_mil_slidemax_s0_test', None),
    ('proposed_mil_slidemax_s0_test', 'no_cons_mil_slidemax_s0_test', None),
    ('proposed_mil_slidemax_s0_test', 'proposed_slidemax_s0_test', None),
    ('proposed_mil_slidemax_s0_test', 'avh_align_s0_test', None),
    ('proposed_mil_s0_test', 'aasist_s0_test', None),
    ('proposed_mil_s0_test', 'avacl_s0_test', None),
    ('proposed_mil_s0_test', 'mrdf_s0_test', None),
    ('proposed_mil_s0_test', 'aasist_s0_test', 'ARVF'),
    ('proposed_mil_slidemax_s0_test', 'aasist_slidemax_s0_test', None),
    ('proposed_mil_slidemax_s0_test', 'avacl_slidemax_s0_test', None),
    ('proposed_mil_slidemax_s0_test', 'mrdf_slidemax_s0_test', None),
    ('proposed_mil_slidemax_s0_test', 'aasist_slidemax_s0_test', 'ARVF'),
    ('unseen_full_s0_test', 'unseen_plain_s0_test', 'AFVR'),
    ('unseen_nocons_s0_test', 'unseen_plain_s0_test', 'AFVR'),
    ('unseen_full_s0_test', 'unseen_nocons_s0_test', 'AFVR'),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--preds', default='results/preds')
    p.add_argument('--out', default='results/stats.csv')
    p.add_argument('--n-boot', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    path = lambda name: os.path.join(args.preds, name + '.csv')
    out = []

    print('95% bootstrap confidence intervals')
    for name in SINGLE:
        if not os.path.exists(path(name)):
            print('  skip (missing):', name)
            continue
        d = load(path(name))
        y = np.array([v[0] for v in d.values()])
        s = np.array([v[1] for v in d.values()])
        auc = roc_auc_score(y, s)
        e = eer(y, s)
        (alo, ahi), (elo, ehi) = boot_ci(y, s, args.n_boot, rng)
        print('  %-32s AUC %.4f [%.4f, %.4f]  EER %.4f [%.4f, %.4f]' % (name, auc, alo, ahi, e, elo, ehi))
        out.append(['ci', name, '', 'all', '%.4f' % auc, '%.4f' % alo, '%.4f' % ahi, '%.4f' % e, '%.4f' % elo, '%.4f' % ehi, ''])

    print('\nPaired bootstrap: AUC(A) - AUC(B) on the same videos')
    for a, b, cat in PAIRS:
        if not (os.path.exists(path(a)) and os.path.exists(path(b))):
            print('  skip (missing):', a, 'vs', b)
            continue
        diff, lo, hi, pval, n = paired(load(path(a), cat), load(path(b), cat), args.n_boot, rng)
        tag = cat or 'all'
        print('  %-30s vs %-30s [%s, n=%d] diff %+.4f [%+.4f, %+.4f] p=%.3f' % (a, b, tag, n, diff, lo, hi, pval))
        out.append(['paired', a, b, tag, '%.4f' % diff, '%.4f' % lo, '%.4f' % hi, '', '', '', '%.4f' % pval])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['kind', 'a', 'b', 'subset', 'value', 'lo', 'hi', 'eer', 'eer_lo', 'eer_hi', 'p'])
        w.writerows(out)
    print('\nwrote', args.out)


if __name__ == '__main__':
    main()
