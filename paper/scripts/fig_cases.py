import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as st
from fig_grid import LABELS, OURS, BASELINES, ellipses

st.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

repo, data, scores, ckdir, out = (Path(a) for a in sys.argv[1:6])
sys.path.insert(0, str(repo))
import models

models.list_models()
import models.pranet as pranet

_r = pranet.res2net50_v1b_26w_4s
pranet.res2net50_v1b_26w_4s = lambda pretrained=False, **k: _r(pretrained=False, **k)
from fig_scores import build, load_gt, predict
from utils.dataloader import TestDataset

COLS = [*BASELINES, OURS]
dice = {}
for n in COLS:
    for r in csv.DictReader(open(scores / f'{n}.csv', encoding='utf-8')):
        dice[n, r['dataset'], r['image']] = float(r['dice'])
ours = sorted(((v, d, i) for (n, d, i), v in dice.items() if n == OURS), key=lambda t: (t[0], t[1], t[2]))
N = len(ours)
QUANT = [(.50, 'Median'), (.25, '25th pct.'), (.10, '10th pct.'), (.05, '5th pct.'), (0.0, 'Worst')]
cases = []
for q, label in QUANT:
    v, d, i = ours[int(round(q * (N - 1)))]
    cases.append(dict(label=label, set=d, image=i, dice=v))
print([(c['label'], c['set'], c['image'], round(c['dice'], 4)) for c in cases], 'Dice below 1e-6:', sum(t[0] < 1e-6 for t in ours))

masknames = {}
for d in st.SETS:
    t = TestDataset(str(data / 'TestDataset' / d / 'images'), str(data / 'TestDataset' / d / 'masks'))
    masknames.update({(d, Path(p).name): Path(m).name for p, m in zip(t.images, t.gts)})
transform = TestDataset(str(data / 'TestDataset' / 'CVC-300' / 'images'), str(data / 'TestDataset' / 'CVC-300' / 'masks')).transform
gts = [load_gt(data / 'TestDataset' / c['set'] / 'masks' / masknames[c['set'], c['image']]) for c in cases]
preds = {}
for n in COLS:
    model = build(n, ckdir / f'{n}.pth')
    for k, c in enumerate(cases):
        preds[n, k] = predict(model, transform, data / 'TestDataset' / c['set'] / 'images' / c['image'], gts[k].shape) > .5

aspect = [g.shape[0] / g.shape[1] for g in gts]
ncol = len(COLS) + 2
W, LEFT, GAP, TOP, TXT, FOOT = st.TEXT_MM, 13.0, .8, 4.2, 3.6, 7.6
SEP, RIGHT = 2.3, 1.6
cw = (W - LEFT - SEP - RIGHT) / ncol
side = cw - GAP
H = TOP + sum(side * a + TXT for a in aspect) + FOOT
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
rows, y = [], H - TOP
for r, c in enumerate(cases):
    h = side * aspect[r]
    y -= h
    img = np.asarray(Image.open(data / 'TestDataset' / c['set'] / 'images' / c['image']).convert('RGB'))
    panels = [('Image', img, None), ('GT', gts[r], None)] + [(LABELS[n], preds[n, r], dice[n, c['set'], c['image']]) for n in COLS]
    for j, (title, im, dsc) in enumerate(panels):
        ax = fig.add_axes([(LEFT + j * cw + (SEP if j == ncol - 1 else 0)) / W, y / H, side / W, h / H])
        ax.imshow(im, cmap='gray', vmin=0, vmax=1, aspect='auto', interpolation='nearest' if j else 'antialiased')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title(title, fontsize=7, pad=2.5, color=st.OURS if title == 'PolypOrient' else st.TEXT,
                         fontweight='bold' if title == 'PolypOrient' else None)
        if j == 0:
            ax.set_ylabel(f"{c['label']}\n{st.SETS[c['set']]}", fontsize=7.5, rotation=0, ha='right', va='center',
                          labelpad=3, linespacing=1.2)
        if dsc is not None:
            ax.text(.5, -.04, f'{dsc:.3f}', transform=ax.transAxes, ha='center', va='top', fontsize=7, color=st.TEXT)
            for cx, cy, rx, ry in ellipses(im, gts[r]):
                ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, fill=False, lw=.8, color=st.ERROR))
            rows.append(dict(case=c['label'], set=c['set'], image=c['image'], model=n if j > 1 else '', dice=f'{dsc:.4f}'))
    y -= TXT
for yb, s in ((4.4, 'Number under each mask: Dice.  Red ellipses: largest regions where the prediction and GT disagree.'),
              (1.6, '$^\\dagger$ImageNet-pretrained encoder.')):
    fig.text(.5, yb / H, s, fontsize=6.5, ha='center', va='baseline', color='#444444')
st.save_exact(fig, out, dpi=600)
with open(out.with_name('figure3_selection.csv'), 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f); wr.writerow(['case', 'set', 'image', 'model', 'dice'])
    for k, c in enumerate(cases):
        for n in COLS:
            wr.writerow([c['label'], c['set'], c['image'], n, f"{dice[n, c['set'], c['image']]:.4f}"])
print('saved', out)
