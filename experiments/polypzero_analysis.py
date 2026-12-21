"""Measurements behind PolypZero, made on trained baseline checkpoints (nothing is trained here).

    python experiments/polypzero_analysis.py motion CHECKPOINT.pth ...
        How far did training turn the kernels away from their random start?

    python experiments/polypzero_analysis.py views CHECKPOINT.pth ... --data_root ./data
        How much does a prediction change when a validation image is turned, moved,
        rescaled or recoloured?  Only the 145 validation images are used.

The model name is read from the file name, e.g. ``edanet.pth`` or ``unet_seed42.pth``.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train
from models import get_model, list_models
from utils.dataloader import PolypDataset

LR, STEPS_PER_EPOCH, DECAY_EPOCH = 1e-4, 163, 50


def load(path):
    names = [n for n in list_models() if Path(path).stem.startswith(n)]
    if not names:
        raise SystemExit(f'No registered model matches {path}')
    name = max(names, key=len)
    train.set_seed(42)                      # the start of a seed 42 run
    model = get_model(name)
    return name, model, torch.load(path, map_location='cpu', weights_only=False)


def rank_correlation(a, b):
    a, b = (np.argsort(np.argsort(v)).astype(float) for v in (a, b))
    return np.corrcoef(a, b)[0, 1]


def motion(paths):
    """Cosine between trained and initial kernels against 1 / sqrt(1 + lr^2 T / std^2)."""
    expected, measured, rows = [], [], []
    for path in paths:
        name, model, saved = load(path)
        early = min(saved['epoch'], DECAY_EPOCH - 1)
        steps = STEPS_PER_EPOCH * (early + .01 * (saved['epoch'] - early))      # lr is ten times lower afterwards
        layers = []
        for key, layer in model.named_modules():
            if not isinstance(layer, torch.nn.Conv2d) or layer.weight.numel() < 256:
                continue
            start, end = (w.detach().flatten().double() for w in (layer.weight, saved['state_dict'][f'{key}.weight']))
            formula = (1 + steps * LR ** 2 / start.square().mean().item()) ** -.5
            layers.append((len(start), formula, F.cosine_similarity(start, end, dim=0).item()))
        size, formula, cosine = np.array(layers).T
        expected += formula.tolist()
        measured += cosine.tolist()
        rows.append((saved['metrics']['mDice'], name, len(layers), np.average(formula, weights=size),
                     np.average(cosine, weights=size)))
    print(f'{"model":22s} {"val Dice":>8s} {"layers":>6s} {"cosine (formula)":>17s} {"cosine (measured)":>18s}')
    for value, name, count, formula, cosine in sorted(rows, reverse=True):
        print(f'{name:22s} {value:8.3f} {count:6d} {formula:17.2f} {cosine:18.2f}')
    print(f'{len(measured)} layers: Pearson {np.corrcoef(expected, measured)[0, 1]:.3f}, '
          f'Spearman {rank_correlation(expected, measured):.3f}')
    if len(rows) > 2:
        print(f'Rank correlation of val Dice with (1 - cosine): '
              f'{rank_correlation([r[0] for r in rows], [1 - r[4] for r in rows]):.2f}')


def turn(x, k, back=False):
    if back:
        return (x.flip(-1) if k >= 4 else x).rot90(-(k % 4), (-2, -1))
    x = x.rot90(k % 4, (-2, -1))
    return x.flip(-1) if k >= 4 else x


def move(x, dy, dx):
    return torch.roll(F.pad(x, (16,) * 4), (dy, dx), (-2, -1))[..., 16:-16, 16:-16]


def score(a, b):
    return ((2 * (a * b).sum((1, 2)) + 1e-8) / (a.sum((1, 2)) + b.sum((1, 2)) + 1e-8)).mean().item()


def views(paths, data_root):
    mean, std = (torch.tensor(v)[None, :, None, None] for v in ([.485, .456, .406], [.229, .224, .225]))
    folder = Path(data_root) / 'TrainDataset'
    data = PolypDataset(str(folder / 'images'), str(folder / 'masks'), 352, is_train=False)
    held = np.random.default_rng(42).permutation(len(data))[:round(len(data) * .1)]
    images, masks = (torch.stack(v) for v in zip(*(data[i] for i in held)))
    images, masks = images * std + mean, masks[:, 0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    offsets = np.random.default_rng(0).integers(-16, 17, (7, 2)).tolist()
    for path in paths:
        name, model, saved = load(path)
        model.load_state_dict(saved['state_dict'])
        model.to(device).eval()

        @torch.no_grad()
        def predict(x):
            parts = []
            for k in range(0, len(x), 5):
                out = model(((x[k:k + 5] - mean) / std).to(device))
                parts.append((out[-1] if isinstance(out, (tuple, list)) else out).sigmoid().cpu())
            return torch.cat(parts)

        def binary(p):
            low, high = p.amin((2, 3), True), p.amax((2, 3), True)
            return ((p - low) / (high - low + 1e-8) > .5).float()[:, 0]

        def rescaled(size):
            x = F.interpolate(images, size=(size, size), mode='bilinear', align_corners=False)
            return F.interpolate(predict(x), size=(352, 352), mode='bilinear', align_corners=False)

        base = predict(images)
        changes = {
            'turned or flipped (7)': [turn(predict(turn(images, k)), k, True) for k in range(1, 8)],
            'moved up to 16 px (7)': [move(predict(move(images, a, b)), -a, -b) for a, b in offsets],
            'rescaled 256, 448 (2)': [rescaled(s) for s in (256, 448)],
            'recoloured (2)': [predict((images * torch.tensor(g)[None, :, None, None]).clamp(0, 1))
                               for g in ((.9, .8, .75), (1.05, 1.15, 1.2))],
        }
        plain = score(binary(base), masks)
        print(f'\n{name}: val Dice {plain:.4f}')
        for label, outputs in changes.items():
            hard = [binary(p) for p in outputs]
            average = score(binary(torch.stack([base, *outputs]).mean(0)), masks)
            print(f'  {label:22s} agreement {np.mean([score(p, binary(base)) for p in hard]):.3f} | '
                  f'worst Dice {min(score(p, masks) for p in hard):.3f} | averaging all views {average - plain:+.4f}',
                  flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('measure', choices=['motion', 'views'])
    parser.add_argument('checkpoints', nargs='+')
    parser.add_argument('--data_root', default='./data')
    args = parser.parse_args()
    motion(args.checkpoints) if args.measure == 'motion' else views(args.checkpoints, args.data_root)
