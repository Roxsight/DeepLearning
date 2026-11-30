import argparse
import json
import os
import subprocess
import tempfile

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import yaml

from src.data.loader import LogMel, MEAN, STD
from src.model import FusionModel

SR = 16000


def load_model(cfg, ckpt, device):
    model = FusionModel(d=cfg['d'], d_proj=cfg['d_proj'], T=cfg['T'], heads=cfg['heads'], r=cfg['r'],
                        dropout=cfg['dropout'], backbone=cfg['backbone'], pretrained=False,
                        freeze_visual=False, use_gate=cfg['use_gate']).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
    model.eval()
    return model


def read_audio(video):
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False).name
    cmd = ['ffmpeg', '-v', 'error', '-y', '-i', video, '-vn', '-ac', '1', '-ar', str(SR), tmp]
    ok = subprocess.run(cmd).returncode == 0
    audio = np.zeros(1, dtype=np.float32)
    if ok:
        audio, _ = sf.read(tmp, dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    os.remove(tmp)
    return audio


def get_windows(duration, seconds, stride, max_windows):
    last = max(0.0, duration - seconds)
    starts = []
    t = 0.0
    while t <= last + 1e-6 and len(starts) < max_windows:
        starts.append(round(t, 3))
        t += stride
    if last - starts[-1] > 0.25 and len(starts) < max_windows:
        starts.append(round(last, 3))
    return starts


def window_inputs(cap, fps, total, audio, start, seconds, T, logmel):
    first = int(round(start * fps))
    last = max(first, min(total - 1, int(round((start + seconds) * fps)) - 1))
    frames = []
    for idx in np.linspace(first, last, T).round().astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, img = cap.read()
        if not ok:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (224, 224))
        frames.append(torch.from_numpy(img).permute(2, 0, 1).float() / 255.0)
    frames = (torch.stack(frames) - MEAN) / STD
    a = int(start * SR)
    clip = audio[a:a + int(seconds * SR)]
    clip = np.pad(clip, (0, max(0, int(seconds * SR) - len(clip))))
    mel = logmel(torch.from_numpy(np.asarray(clip, dtype=np.float32)))
    return frames, mel


def find_fake_segments(video, metadata):
    if not metadata:
        return None
    with open(metadata) as f:
        meta = json.load(f)
    if isinstance(meta, dict):
        meta = list(meta.values())
    path = os.path.abspath(video).replace('\\', '/')
    for m in meta:
        if path.endswith('/' + m['file']):
            return m.get('fake_periods') or []
    return None


def make_plot(times, probs, ubar, duration, segments, verdict, score, size, dpi=100):
    fig, ax = plt.subplots(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
    if segments:
        for i, (a, b) in enumerate(segments):
            ax.axvspan(a, b, color='tab:red', alpha=0.2, label='true fake segment' if i == 0 else None)
    ax.plot(times, probs, 'o-', color='tab:red', label='P(fake) per window')
    ax.plot(times, ubar, 's--', color='tab:blue', label='inconsistency ū')
    ax.axhline(0.5, color='grey', lw=0.8, ls=':')
    ax.set_xlim(0, max(duration, 2.0))
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('score')
    ax.set_title('%s  (video score %.3f)' % (verdict, score))
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    x0 = ax.transData.transform((0, 0))[0]
    x1 = ax.transData.transform((ax.get_xlim()[1], 0))[0]
    bbox = ax.get_window_extent()
    y_top = img.shape[0] - bbox.y1
    y_bot = img.shape[0] - bbox.y0
    return fig, img, (x0, x1, ax.get_xlim()[1], int(y_top), int(y_bot))


def write_video(video, out_path, panel, mapping, times, probs, verdict, fps, width):
    x0, x1, xmax, y_top, y_bot = mapping
    cap = cv2.VideoCapture(video)
    tmp = out_path + '.noaudio.mp4'
    writer = None
    color = (0, 0, 255) if verdict == 'FAKE' else (0, 160, 0)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        h = int(frame.shape[0] * width / frame.shape[1])
        frame = cv2.resize(frame, (width, h))
        cv2.putText(frame, verdict, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        j = int(np.argmin(np.abs(np.asarray(times) - t)))
        cv2.putText(frame, 'P(fake) now: %.2f' % probs[j], (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        p = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR).copy()
        x = int(x0 + (x1 - x0) * min(t, xmax) / xmax)
        cv2.line(p, (x, y_top), (x, y_bot), (0, 0, 0), 2)
        both = np.vstack([frame, p])
        if writer is None:
            writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (both.shape[1], both.shape[0]))
        writer.write(both)
        i += 1
    cap.release()
    writer.release()
    cmd = ['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-i', video, '-map', '0:v', '-map', '1:a?',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', out_path]
    if subprocess.run(cmd).returncode == 0:
        os.remove(tmp)
    else:
        os.replace(tmp, out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--ckpt', default='results/ckpt/proposed_mil_s0.pt')
    parser.add_argument('--config', default='configs/proposed.yaml')
    parser.add_argument('--metadata', default=None)
    parser.add_argument('--out-dir', default='demo_out')
    parser.add_argument('--stride', type=float, default=1.0)
    parser.add_argument('--max-windows', type=int, default=20)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--override', nargs='*', default=[])
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for item in args.override:
        key, value = item.split('=', 1)
        cfg[key] = yaml.safe_load(value)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(cfg, args.ckpt, device)
    seconds = 2.0

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps
    audio = read_audio(args.video)
    logmel = LogMel()
    starts = get_windows(duration, seconds, args.stride, args.max_windows)

    frames, mels = [], []
    for s in starts:
        fr, me = window_inputs(cap, fps, total, audio, s, seconds, cfg['T'], logmel)
        frames.append(fr)
        mels.append(me)
    cap.release()

    with torch.no_grad():
        out = model(torch.stack(frames).to(device), torch.stack(mels).to(device))
    probs = torch.sigmoid(out['logit'].float()).cpu().numpy()
    ubar = out['u_bar'].float().cpu().numpy()
    times = [s + seconds / 2 for s in starts]
    score = float(probs.max())
    verdict = 'FAKE' if score >= 0.5 else 'REAL'

    segments = find_fake_segments(args.video, args.metadata)
    name = os.path.splitext(os.path.basename(args.video))[0]
    os.makedirs(args.out_dir, exist_ok=True)

    print('video: %s  (%.1f s, %d windows)' % (args.video, duration, len(starts)))
    print('verdict: %s, video score (max over windows) %.3f' % (verdict, score))
    for s, p, u in zip(starts, probs, ubar):
        print('  window %5.1f to %5.1f s   P(fake) %.3f   u_bar %.3f' % (s, s + seconds, p, u))
    if segments is not None:
        print('true fake segments:', segments if segments else 'none (real video)')

    fig, _, _ = make_plot(times, probs, ubar, duration, segments, verdict, score, (900, 360))
    png = os.path.join(args.out_dir, name + '_plot.png')
    fig.savefig(png, dpi=150)
    plt.close(fig)

    fig, panel, mapping = make_plot(times, probs, ubar, duration, segments, verdict, score, (args.width, 260))
    plt.close(fig)
    mp4 = os.path.join(args.out_dir, name + '_demo.mp4')
    write_video(args.video, mp4, panel, mapping, times, probs, verdict, fps, args.width)
    print('saved', png)
    print('saved', mp4)


if __name__ == '__main__':
    main()
