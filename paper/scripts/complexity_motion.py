import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

repo, ckdir, abldir, out = (Path(a) for a in sys.argv[1:5])
sys.path.insert(0, str(repo))
import models

models.list_models()
import models.pranet as pranet

_res2net = pranet.res2net50_v1b_26w_4s
pranet.res2net50_v1b_26w_4s = lambda pretrained=False, **k: _res2net(pretrained=False, **k)
import thop
import train
from models import get_model

torch.set_num_threads(2)
out.mkdir(parents=True, exist_ok=True)
MODELS = {
    'unet': ckdir / 'unet.pth', 'pranet': ckdir / 'pranet.pth', 'cmunext': ckdir / 'cmunext.pth',
    'fast_scnn': ckdir / 'fast_scnn.pth', 'nanonet_orig': ckdir / 'nanonet_orig.pth',
    'espnetv2_orig': ckdir / 'espnetv2_orig.pth', 'enet_orig': ckdir / 'enet_orig.pth',
    'edanet_orig': ckdir / 'edanet_orig.pth', 'edanet_eq': ckdir / 'edanet_eq.pth',
    'tinyunet': ckdir / 'tinyunet.pth', 'mkunet': ckdir / 'mkunet.pth', 'malunet': ckdir / 'malunet.pth',
    'egeunet_orig': ckdir / 'egeunet_orig.pth', 'dhrnet': ckdir / 'dhrnet.pth',
    'polyporient': ckdir / 'polyporient.pth',
}
for v in ('no_rr', 'no_aci', 'no_fov', 'c4', 'global_std', 'no_rr_wide'):
    MODELS[f'polyporient_abl_{v}'] = abldir / f'polyporient_abl_{v}.pth'

def untie(model):
    for module in model.modules():
        for key, p in list(module._parameters.items()):
            if p is not None:
                module._parameters[key] = torch.nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad)
    return model

def macs_thop(model):
    m = copy.deepcopy(model).eval()
    ops = m.profiling_custom_ops() if hasattr(m, 'profiling_custom_ops') else {}
    with torch.no_grad():
        macs, _ = thop.profile(m, inputs=(torch.randn(1, 3, 352, 352),), custom_ops=ops, verbose=False)
    return macs

def macs_torch(model, per_module=False):
    m = copy.deepcopy(model).eval()
    counter = FlopCounterMode(display=False, depth=None)
    with torch.no_grad(), counter:
        m(torch.randn(1, 3, 352, 352))
    if not per_module:
        return counter.get_total_flops() / 2
    return {k: sum(v.values()) / 2 for k, v in counter.get_flop_counts().items()}

rows = []
for name in MODELS:
    torch.manual_seed(0)
    model = untie(get_model(name)).eval()
    params = sum(p.numel() for p in model.parameters())
    rows.append(dict(model=name, params=params, gmacs_thop=round(macs_thop(model) / 1e9, 4),
                     gmacs_torch=round(macs_torch(model) / 1e9, 4)))
    print(rows[-1], flush=True)
with open(out / 'complexity.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)

model = get_model('polyporient').eval()
shapes = {}
hooks = [m.register_forward_hook(lambda mod, i, o, n=n: shapes.__setitem__(n, tuple(o.shape)))
         for n, m in model.named_modules() if n.count('.') <= 1 and n]
per = macs_torch(model, per_module=True)
for h in hooks:
    h.remove()
stage_rows = []
for n, m in model.named_modules():
    if n.count('.') == 1 or n in ('input_norm',):
        stage_rows.append(dict(module=n, out_shape='x'.join(map(str, shapes.get(n, ()))),
                               params=sum(p.numel() for p in m.parameters()),
                               gmacs=round(per.get(f'{type(model).__name__}.{n}', per.get(n, 0.0)) / 1e9, 5)))
with open(out / 'stages.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, stage_rows[0]); w.writeheader(); w.writerows(stage_rows)
print('stages total params', sum(r['params'] for r in stage_rows), 'model', sum(p.numel() for p in model.parameters()))
print('flop-counter keys sample', list(per)[:8])

LR, STEPS, DECAY = 1e-4, 163, 50

def lr2(epoch):
    return STEPS * sum((LR * .1 ** (e // DECAY)) ** 2 for e in range(1, epoch + 1))

mrows, lrows = [], []
for name, path in MODELS.items():
    if name == 'pranet':
        continue
    train.set_seed(42)
    start_model = get_model(name)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    state = {k[7:] if k.startswith('module.') else k: v for k, v in saved['state_dict'].items()}
    budget = lr2(saved['epoch'])
    if name.startswith('polyporient'):
        from models.polyporient_ablation import named_kernels
        kernels = [(k, w) for k, w, _ in named_kernels(start_model)]
    else:
        kernels = [(f'{k}.weight', m.weight) for k, m in start_model.named_modules()
                   if isinstance(m, torch.nn.Conv2d)]
    sizes, formula, cosine = [], [], []
    for key, w0 in kernels:
        if w0.numel() < 256 or key not in state:
            continue
        a, b = w0.detach().flatten().double(), state[key].flatten().double()
        std = a.square().mean().sqrt().item()
        f_ = (1 + budget / std ** 2) ** -.5
        c_ = F.cosine_similarity(a, b, dim=0).item()
        sizes.append(a.numel()); formula.append(f_); cosine.append(c_)
        lrows.append(dict(model=name, layer=key, size=a.numel(), init_std=std, formula=f_, cosine=c_))
    mrows.append(dict(model=name, epoch=saved['epoch'], val_dice=saved.get('metrics', {}).get('mDice'),
                      layers=len(sizes), init_std=float(np.average([r['init_std'] for r in lrows if r['model'] == name], weights=sizes)),
                      formula=float(np.average(formula, weights=sizes)), cosine=float(np.average(cosine, weights=sizes))))
    print(mrows[-1], flush=True)
for fn, R in (('motion.csv', mrows), ('motion_layers.csv', lrows)):
    with open(out / fn, 'w', newline='') as f:
        w = csv.DictWriter(f, R[0]); w.writeheader(); w.writerows(R)
fo, me = np.array([r['formula'] for r in lrows]), np.array([r['cosine'] for r in lrows])
rk = lambda v: np.argsort(np.argsort(v)).astype(float)
print(f'{len(lrows)} layers: Pearson {np.corrcoef(fo, me)[0, 1]:.3f}, Spearman {np.corrcoef(rk(fo), rk(me))[0, 1]:.3f}')
