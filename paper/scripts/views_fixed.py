import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

repo, data, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(repo))
import models

models.list_models()
from models import get_model
from utils.dataloader import PolypDataset

def rotate(x, degrees):
    a = math.radians(degrees)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0.], [math.sin(a), math.cos(a), 0.]], dtype=x.dtype)
    grid = F.affine_grid(theta.expand(len(x), 2, 3), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

def frame(x, width):
    x = x.clone()
    x[..., :width, :] = x[..., -width:, :] = 0
    x[..., :, :width] = x[..., :, -width:] = 0
    return x

def turn(x, k, back=False):
    if back:
        return (x.flip(-1) if k >= 4 else x).rot90(-(k % 4), (-2, -1))
    x = x.rot90(k % 4, (-2, -1))
    return x.flip(-1) if k >= 4 else x

def dice(a, b):
    return ((2 * (a * b).sum((1, 2)) + 1e-8) / (a.sum((1, 2)) + b.sum((1, 2)) + 1e-8)).mean().item()

torch.set_num_threads(12)
mean, std = (torch.tensor(v)[None, :, None, None] for v in ([.485, .456, .406], [.229, .224, .225]))
folder = data / 'TrainDataset'
ds = PolypDataset(str(folder / 'images'), str(folder / 'masks'), 352, is_train=False)
held = np.random.default_rng(42).permutation(len(ds))[:max(1, round(len(ds) * .1))]
images, masks = (torch.stack(v) for v in zip(*(ds[i] for i in held)))
images, masks = images * std + mean, masks[:, 0]
size = images.shape[-1]
centre = (torch.arange(size) + .5 - size / 2) ** 2
disc = ((centre[:, None] + centre[None]) <= (size / 2 - 2) ** 2).float()
everywhere = torch.ones(size, size)

def inside(width):
    region = torch.zeros(size, size)
    region[width:-width, width:-width] = 1
    return region

same = lambda p: p
CHANGES = {
    'turn 90/180/270': [(lambda x, k=k: turn(x, k), lambda p, k=k: turn(p, k, True), everywhere) for k in (1, 2, 3)],
    'flip (4)': [(lambda x, k=k: turn(x, k), lambda p, k=k: turn(p, k, True), everywhere) for k in (4, 5, 6, 7)],
    'turn 15/30/45': [(lambda x, a=a: rotate(x, a), lambda p, a=a: rotate(p, -a), disc) for a in (15, 30, 45)],
    'recolour (2)': [(lambda x, g=g: (x * torch.tensor(g)[None, :, None, None]).clamp(0, 1), same, everywhere)
                     for g in ((.9, .8, .75), (1.05, 1.15, 1.2))],
    'black frame 24/48': [(lambda x, w=w: frame(x, w), same, inside(w)) for w in (24, 48)],
}
rows = []
for spec in sys.argv[4:]:
    name, path = spec.split('=', 1)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model = get_model(name)
    state = {k[7:] if k.startswith('module.') else k: v for k, v in saved['state_dict'].items()}
    model.load_state_dict(state)
    model.eval()

    @torch.no_grad()
    def predict(x):
        parts = []
        for k in range(0, len(x), 5):
            o = model((x[k:k + 5] - mean) / std)
            o = torch.sigmoid(o[-1] if isinstance(o, (tuple, list)) else o)
            low, high = o.amin((2, 3), True), o.amax((2, 3), True)
            parts.append(((o - low) / (high - low + 1e-8) > .5).float())
        return torch.cat(parts)

    base = predict(images)[:, 0]
    val = dice(base, masks)
    recorded = saved.get('metrics', {}).get('mDice')
    ok = recorded is not None and abs(val - recorded) <= 2e-3
    row = dict(model=name, val_dice=val, recorded_val_dice=recorded, check='ok' if ok else 'MISMATCH')
    print(f'{name}: val Dice {val:.4f} (recorded {recorded:.4f}) {row["check"]}', flush=True)
    if not ok:
        rows.append(row)
        continue
    for label, transforms in CHANGES.items():
        agreement, accuracy = [], []
        for forward, back, region in transforms:
            seen = (back(predict(forward(images))) > .5).float()[:, 0]
            agreement.append(dice(seen * region, base * region))
            accuracy.append(dice(seen * region, masks * region))
        row[f'{label} agreement'], row[f'{label} dice'] = float(np.mean(agreement)), float(np.mean(accuracy))
        row[f'{label} min agreement'] = float(np.min(agreement))
        print(f'   {label:18s} agreement {row[f"{label} agreement"]:.4f} (min {row[f"{label} min agreement"]:.4f}) '
              f'dice {row[f"{label} dice"]:.4f}', flush=True)
    rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('model', 'val_dice', 'recorded_val_dice', 'check'), k))
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
print('VIEWS DONE', flush=True)
