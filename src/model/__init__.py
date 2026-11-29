from .model import FusionModel
from .losses import get_loss, cons_loss
from .baselines import BASELINES


def build_model(cfg, pretrained=True):
    name = cfg.get('model', 'fusion')
    args = dict(d=cfg['d'], d_proj=cfg['d_proj'], T=cfg['T'], dropout=cfg['dropout'],
                backbone=cfg['backbone'], pretrained=pretrained, freeze_visual=cfg['freeze_visual'])
    if name == 'fusion':
        return FusionModel(heads=cfg['heads'], r=cfg['r'], use_gate=cfg['use_gate'], **args)
    if name == 'aasist':
        return BASELINES[name](T=cfg['T'], pretrained=pretrained)
    return BASELINES[name](tau=cfg.get('tau', 0.07), **args)
