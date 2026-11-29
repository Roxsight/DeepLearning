import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoders import VideoEncoder, AudioEncoder


def empty_out(logit, fv, fa, proj_v, proj_a):
    pv = F.normalize(proj_v(fv), dim=-1)
    pa = F.normalize(proj_a(fa), dim=-1)
    s = (pv * pa).sum(-1)
    u = (1.0 - s) / 2.0
    g = torch.ones_like(u)
    return {'logit': logit, 'u': u, 's': s, 'g': g, 'pv': pv, 'pa': pa,
            'u_bar': u.mean(1), 'mil_logit': torch.zeros_like(logit)}


def split_labels(cats, device):
    a = torch.tensor([1.0 if c in ('AFVR', 'AFVF') else 0.0 for c in cats], device=device)
    v = torch.tensor([1.0 if c in ('ARVF', 'AFVF') else 0.0 for c in cats], device=device)
    return a, v


class JointEncoder(nn.Module):
    def __init__(self, d, T, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.mod = nn.Parameter(torch.zeros(1, 2, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, 1, T, d))
        nn.init.trunc_normal_(self.mod, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, dropout=dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, fv, fa):
        x = torch.stack([fv, fa], dim=1) + self.mod + self.pos
        x = x.flatten(1, 2)
        return self.norm(self.encoder(x))


class AVACL(nn.Module):
    def __init__(self, d=256, d_proj=128, T=16, dropout=0.1, backbone='vit_base_patch16_224',
                 pretrained=True, freeze_visual=False, tau=0.07, **kw):
        super().__init__()
        self.tau = tau
        self.video = VideoEncoder(d, backbone, pretrained, freeze_visual)
        self.audio = AudioEncoder(d, t_out=T, dropout=dropout)
        self.joint = JointEncoder(d, T, dropout=dropout)
        self.proj_v = nn.Linear(d, d_proj, bias=False)
        self.proj_a = nn.Linear(d, d_proj, bias=False)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, frames, mel):
        fv = self.video(frames)
        fa = self.audio(mel)
        z = self.joint(fv, fa)
        logit = self.head(z.mean(1)).squeeze(-1)
        out = empty_out(logit, fv, fa, self.proj_v, self.proj_a)
        out['cv'] = F.normalize(self.proj_v(fv.mean(1)), dim=-1)
        out['ca'] = F.normalize(self.proj_a(fa.mean(1)), dim=-1)
        return out

    def aux_loss(self, out, labels, cats):
        real = labels < 0.5
        if real.sum() < 2:
            return out['logit'].new_zeros(()).float()
        cv = out['cv'][real].float()
        ca = out['ca'][real].float()
        sim = cv @ ca.t() / self.tau
        idx = torch.arange(sim.size(0), device=sim.device)
        return 0.5 * (F.cross_entropy(sim, idx) + F.cross_entropy(sim.t(), idx))


class MRDF(nn.Module):
    def __init__(self, d=256, d_proj=128, T=16, dropout=0.1, backbone='vit_base_patch16_224',
                 pretrained=True, freeze_visual=False, **kw):
        super().__init__()
        self.video = VideoEncoder(d, backbone, pretrained, freeze_visual)
        self.audio = AudioEncoder(d, t_out=T, dropout=dropout)
        self.joint = JointEncoder(d, T, dropout=dropout)
        self.proj_v = nn.Linear(d, d_proj, bias=False)
        self.proj_a = nn.Linear(d, d_proj, bias=False)
        self.match_w = nn.Parameter(torch.tensor(10.0))
        self.match_b = nn.Parameter(torch.tensor(-5.0))
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.head_v = nn.Linear(d, 1)
        self.head_a = nn.Linear(d, 1)

    def forward(self, frames, mel):
        fv = self.video(frames)
        fa = self.audio(mel)
        z = self.joint(fv, fa)
        logit = self.head(z.mean(1)).squeeze(-1)
        out = empty_out(logit, fv, fa, self.proj_v, self.proj_a)
        cv = F.normalize(self.proj_v(fv.mean(1)), dim=-1)
        ca = F.normalize(self.proj_a(fa.mean(1)), dim=-1)
        out['match_logit'] = self.match_w * (cv * ca).sum(-1) + self.match_b
        out['logit_v'] = self.head_v(fv.mean(1)).squeeze(-1)
        out['logit_a'] = self.head_a(fa.mean(1)).squeeze(-1)
        return out

    def aux_loss(self, out, labels, cats):
        ya, yv = split_labels(cats, labels.device)
        paired = 1.0 - labels
        l_cross = F.binary_cross_entropy_with_logits(out['match_logit'].float(), paired)
        l_v = F.binary_cross_entropy_with_logits(out['logit_v'].float(), yv)
        l_a = F.binary_cross_entropy_with_logits(out['logit_a'].float(), ya)
        return l_cross + 0.5 * (l_v + l_a)


class DWF(nn.Module):
    def __init__(self, d=256, d_proj=128, T=16, dropout=0.1, backbone='vit_base_patch16_224',
                 pretrained=True, freeze_visual=False, **kw):
        super().__init__()
        self.video = VideoEncoder(d, backbone, pretrained, freeze_visual)
        self.audio = AudioEncoder(d, t_out=T, dropout=dropout)
        layer = nn.TransformerEncoderLayer(d, 4, dim_feedforward=4 * d, dropout=dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.proj_v = nn.Linear(d, d_proj, bias=False)
        self.proj_a = nn.Linear(d, d_proj, bias=False)
        self.weigher = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, frames, mel):
        fv = self.video(frames)
        fa = self.audio(mel)
        b = fv.shape[0]
        x = torch.cat([self.cls.expand(b, -1, -1), fv], dim=1)
        hv = self.temporal(x)[:, 0]
        ha = fa.mean(1)
        w = torch.softmax(self.weigher(torch.cat([hv, ha], dim=-1)), dim=-1)
        h = w[:, :1] * hv + w[:, 1:] * ha
        logit = self.head(h).squeeze(-1)
        out = empty_out(logit, fv, fa, self.proj_v, self.proj_a)
        out['g'] = w[:, :1].expand(-1, fv.shape[1])
        return out


AASIST_DIR = Path(__file__).resolve().parents[2] / 'baselines' / 'aasist'
AASIST_CFG = {'architecture': 'AASIST', 'nb_samp': 64600, 'first_conv': 128,
              'filts': [70, [1, 32], [32, 32], [32, 64], [64, 64]], 'gat_dims': [64, 32],
              'pool_ratios': [0.5, 0.7, 0.5, 0.5], 'temperatures': [2.0, 2.0, 100.0, 100.0]}


class AASISTNet(nn.Module):
    needs_wave = True

    def __init__(self, T=16, pretrained=True, **kw):
        super().__init__()
        spec = importlib.util.spec_from_file_location('aasist_model', AASIST_DIR / 'AASIST.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.net = mod.Model(AASIST_CFG)
        if pretrained:
            state = torch.load(AASIST_DIR / 'AASIST.pth', map_location='cpu')
            self.net.load_state_dict(state)
        self.T = T

    def forward(self, frames, mel, wave):
        _, out = self.net(wave)
        out = out.float()
        logit = out[:, 0] - out[:, 1]
        b = logit.shape[0]
        zeros = logit.new_zeros(b, self.T)
        return {'logit': logit, 'u': zeros, 's': zeros, 'g': zeros, 'u_bar': logit.new_zeros(b),
                'mil_logit': logit.new_zeros(b)}


BASELINES = {'avacl': AVACL, 'mrdf': MRDF, 'dwf': DWF, 'aasist': AASISTNet}
