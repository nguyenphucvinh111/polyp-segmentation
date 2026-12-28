import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(sys.argv[1])
OURS = 'polyporient'
df = pd.read_csv(PAPER / 'data' / 'polypgen' / 'per_image_dice.csv')
pos = df[(df.seed == 42) & (df.gt_empty == 0)]
assert pos.groupby('model').size().eq(1411).all(), pos.groupby('model').size()
p0 = pos[pos.model == OURS].set_index('image')
edges = np.quantile(p0.gt_frac, [0, .2, .4, .6, .8, 1])
q = pd.cut(p0.gt_frac, edges, include_lowest=True, labels=False)
dice = pos.pivot_table(index='image', columns='model', values='mDice')
rng = np.random.default_rng(0)
rows = []
LATE = ['dhrnet']
for model in [OURS] + sorted(m for m in dice.columns if m != OURS and m not in LATE) + [m for m in LATE if m in dice.columns]:
    for k in range(5):
        v = dice.loc[q.index[q == k], model].to_numpy()
        boot = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
        rows.append(dict(model=model, quintile=k + 1, low_edge=edges[k], high_edge=edges[k + 1], n=len(v),
                         mean=float(v.mean()), ci_low=float(np.percentile(boot, 2.5)),
                         ci_high=float(np.percentile(boot, 97.5))))
out = pd.DataFrame(rows)
out.to_csv(PAPER / 'data' / 'polypgen' / 'sizes.csv', index=False)
for m in (OURS, 'pranet', 'unet', 'edanet_orig', 'mkunet', 'tinyunet'):
    r = out[out.model == m]
    print(f'{m:16s}', ' '.join(f"Q{k} {a:.3f} [{b:.3f}, {c:.3f}]" for k, a, b, c in zip(r.quintile, r['mean'], r.ci_low, r.ci_high)))
print('edges %', ' '.join(f'{100 * e:.2f}' for e in edges), '| n', out[out.model == OURS].n.tolist())
