import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collections import defaultdict

import numpy as np
import torch
import yaml

from src.data.loader import build_loaders
from src.model import FusionModel
from src.train import get_metrics, save_preds, log_runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/proposed.yaml')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--splits', default='splits_sliding/splits.json')
    p.add_argument('--processed', default='data/processed_sliding')
    p.add_argument('--method', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--override', nargs='*', default=[])
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for item in args.override:
        key, value = item.split('=', 1)
        cfg[key] = yaml.safe_load(value)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = bool(cfg['amp']) and device.type == 'cuda'
    model = FusionModel(d=cfg['d'], d_proj=cfg['d_proj'], T=cfg['T'], heads=cfg['heads'], r=cfg['r'],
                        dropout=cfg['dropout'], backbone=cfg['backbone'], pretrained=False,
                        freeze_visual=False, use_gate=cfg['use_gate']).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device), strict=False)
    model.eval()

    loader = build_loaders(args.splits, cfg['batch_size'], cfg['num_workers'], processed_root=args.processed)['test']
    probs = defaultdict(list)
    us = defaultdict(list)
    gs = defaultdict(list)
    labels = {}
    cats = {}
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(batch['frames'].to(device), batch['mel'].to(device))
            p_fake = torch.sigmoid(out['logit'].float()).cpu()
            u = out['u_bar'].float().cpu()
            g = out['g'].float().mean(1).cpu()
            for i, vid in enumerate(batch['video_id']):
                probs[vid].append(p_fake[i].item())
                us[vid].append(u[i].item())
                gs[vid].append(g[i].item())
                labels[vid] = int(batch['label'][i])
                cats[vid] = batch['category'][i]

    windows = [len(v) for v in probs.values()]
    print('%d videos, %.1f windows per video on average' % (len(probs), np.mean(windows)))
    for agg in ['max', 'mean']:
        f = np.max if agg == 'max' else np.mean
        rows = [(v, labels[v], cats[v], float(f(probs[v])), float(np.mean(us[v])), float(np.mean(gs[v]))) for v in probs]
        metrics = get_metrics([r[1] for r in rows], [r[3] for r in rows])
        name = '%s_slide%s' % (args.method, agg)
        log_runs('results/runs.csv', name, args.seed, 'test', metrics)
        save_preds('results/preds/%s_s%d_test.csv' % (name, args.seed), rows)
        print(name, {k: round(v, 4) for k, v in metrics.items()})


if __name__ == '__main__':
    main()
