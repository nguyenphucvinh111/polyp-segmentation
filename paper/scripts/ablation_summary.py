import csv
import sys
from pathlib import Path

import numpy as np
import torch

repo, scores, weights, out = (Path(a) for a in sys.argv[1:5])
sys.path.insert(0, str(repo))
import models

models.list_models()
import thop
from models import get_model

SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')
LABELS = {
    'full': 'PolypOrient (full)',
    'no_rr': 'w/o RR-Conv (independent kernels, same params)',
    'no_aci': 'w/o ACI (PyTorch default init)',
    'no_fov': 'w/o FoV-Std',
    'c4': 'RR-Conv with 4 orientations (same params)',
    'global_std': 'FoV-Std over all pixels',
    'no_rr_wide': 'Independent kernels, same widths (8x params)',
}

def name(variant):
    return 'polyporient' if variant == 'full' else f'polyporient_abl_{variant}'

def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    adjusted, running = np.empty(len(p_values)), 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted

def paired_tests(differences, rounds=10000, seed=0):
    rng = np.random.default_rng(seed)
    observed = float(np.mean([d.mean() for d in differences.values()]))
    boot, flips = np.zeros(rounds), np.zeros(rounds)
    for d in differences.values():
        boot += d[rng.integers(0, len(d), (rounds, len(d)))].mean(1)
        flips += (d * rng.choice((-1.0, 1.0), (rounds, len(d)))).mean(1)
    boot, flips = boot / len(differences), flips / len(differences)
    low, high = np.percentile(boot, [2.5, 97.5])
    p = (1 + np.sum(np.abs(flips) >= abs(observed) - 1e-12)) / (rounds + 1)
    return observed, float(low), float(high), float(p)

def per_image(variant):
    with open(scores / f'{name(variant)}.csv', newline='', encoding='utf-8') as handle:
        return {(r['dataset'], r['image']): float(r['dice']) for r in csv.DictReader(handle)}

def complexity(variant):
    model = get_model(name(variant)).eval()
    ops = model.profiling_custom_ops() if hasattr(model, 'profiling_custom_ops') else {}
    macs, _ = thop.profile(model, inputs=(torch.randn(1, 3, 352, 352),), custom_ops=ops, verbose=False)
    return sum(p.numel() for p in model.parameters()), macs / 1e9

full = per_image('full')
keys = sorted(full)
rows = []
for variant in LABELS:
    dice = per_image(variant)
    if sorted(dice) != keys:
        raise SystemExit(f'{name(variant)} was scored on other images than the full model')
    checkpoint = torch.load(weights / f'{name(variant)}.pth', map_location='cpu', weights_only=True)
    params, gmacs = complexity(variant)
    row = dict(variant=variant, label=LABELS[variant], params=params, gmacs=gmacs,
               Val=round(float(checkpoint['best_dice']), 4))
    for s in SETS:
        row[s] = round(float(np.mean([dice[k] for k in keys if k[0] == s])), 4)
    row['Mean'] = float(np.mean([row[s] for s in SETS]))
    if variant != 'full':
        differences = {s: np.array([dice[k] for k in keys if k[0] == s]) - np.array([full[k] for k in keys if k[0] == s])
                       for s in SETS}
        row['dImage'], row['CI low'], row['CI high'], row['p'] = paired_tests(differences)
        for s, d in differences.items():
            row[f'd {s}'] = float(d.mean())
    rows.append(row)
tested = [row for row in rows if 'p' in row]
for row, adjusted in zip(tested, holm([row['p'] for row in tested])):
    row['p Holm'] = float(adjusted)
fields = ['variant', 'label', 'params', 'gmacs', 'Val', *SETS, 'Mean', 'dImage', 'CI low', 'CI high', 'p',
          *[f'd {s}' for s in SETS], 'p Holm']
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, 'w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fields)
    writer.writeheader()
    writer.writerows(rows)
print(f'{len(rows)} rows written to {out}')
