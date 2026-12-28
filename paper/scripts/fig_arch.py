import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as st

st.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

repo, data, ckpt, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
NAME = 'cju31w6goazci0799n014ly1q.png'

sys.path.insert(0, str(repo))
import models

models.list_models()
from models import get_model
from utils.dataloader import TestDataset

folder = data / 'TestDataset' / 'Kvasir'
ds = TestDataset(str(folder / 'images'), str(folder / 'masks'), 352)
model = get_model('polyporient')
model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict'])
model.eval()
img = Image.open(folder / 'images' / NAME).convert('RGB')
with torch.no_grad():
    logit = model(ds.transform(img).unsqueeze(0))
p = torch.sigmoid(logit)[0, 0].numpy()
mask = (p - p.min()) / (p.max() - p.min() + 1e-8) > .5
thumb = np.asarray(img.resize((352, 352), Image.BILINEAR))

W, H = 136, 75
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')
ENC, DEC, EDGE, AUX, NOTE = '#E4E9EF', '#F2E7E3', '#3C4043', '#80868B', '#444444'

def box(x, y, w, h, fill, text=None, size=7.5, edge=EDGE, lw=.6, round_=.6):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f'round,pad=0,rounding_size={round_}',
                                fc=fill, ec=edge, lw=lw))
    if text:
        ax.text(x, y, text, ha='center', va='center', fontsize=size, color=st.TEXT, linespacing=1.15)

def arrow(a, b, color=EDGE, lw=.7, dashed=False, ms=5.5, conn=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw,
                                 ls='--' if dashed else '-', shrinkA=0, shrinkB=0,
                                 connectionstyle=conn or 'arc3,rad=0', capstyle='butt', joinstyle='round'))

def plus(x, y, r):
    ax.add_patch(plt.Circle((x, y), r, fc='white', ec=EDGE, lw=.6, zorder=5))
    ax.plot([x - r * .6, x + r * .6], [y, y], color=EDGE, lw=.6, zorder=6)
    ax.plot([x, x], [y - r * .6, y + r * .6], color=EDGE, lw=.6, zorder=6)

def note(x, y, s, **k):
    ax.text(x, y, s, fontsize=k.pop('size', 7), color=k.pop('color', NOTE), **k)

R, GAP = 1.4, 3.0
REACH = .3 + GAP + R
ROWS = [(50, 16), (38, 12), (27.5, 9), (18.5, 7)]
WIDTH = [7.5, 8.5, 9.5, 10.5]
FEAT, SCALE = [8, 16, 24, 32], ['1/4', '1/8', '1/16', '1/32']

fx, sx, y1 = 8, 24, ROWS[0][0]
ax.imshow(thumb, extent=(fx - 7.5, fx + 7.5, 58, 73), zorder=1)
note(fx + 9, 67.2, 'Input frame\n$3\\times352\\times352$', size=7.5, color=st.TEXT, va='center', linespacing=1.2)
box(fx, y1, 12, 8.6, '#FFFFFF', 'FoV-Std')
arrow((fx, 57.7), (fx, y1 + 4.3 + .1))
box(sx, y1, 11, 8.6, ENC, 'Stem')
note(sx, y1 - 4.3 - .8, '$6{\\times}8$, 1/4', ha='center', va='top')
arrow((fx + 6 + .1, y1), (sx - 5.5 - .1, y1))

enc, left = [], sx + 5.5 + 4.0
for k, ((y, h), w) in enumerate(zip(ROWS, WIDTH)):
    if k:
        px, py, pw, _ = enc[-1]
        bx = px + pw / 2 + REACH
        left = bx - 1.7
        arrow((bx, py), (bx, y + h / 2 + .3))
        ax.add_patch(plt.Circle((bx, py), .45, fc=EDGE, ec='none', zorder=6))
        note(bx + .7, (py + y + h / 2) / 2, 'pool', size=6.5, color='#5F6368', ha='left', va='center')
    x = left + w / 2
    enc.append((x, y, w, h))
    box(x, y, w, h, ENC, f'E{k + 1}')
    note(x, y - h / 2 - .8, f'${FEAT[k]}{{\\times}}8$, {SCALE[k]}', ha='center', va='top')
arrow((sx + 5.5 + .1, y1), (enc[0][0] - enc[0][2] / 2 - .3, y1))

d3_left = enc[3][0] + enc[3][2] / 2 + 3.0 + REACH
axis = (enc[2][0] + d3_left + enc[2][2] / 2) / 2
src, dec = enc[3], []
for k, name in enumerate(['D3', 'D2', 'D1']):
    ex, ey, ew, eh = enc[2 - k]
    x, y, w, h = 2 * axis - ex, ey, ew, eh
    sxx, syy, sww, shh = src
    pxx = x - w / 2 - REACH
    plus(pxx, y, R)
    if k == 0:
        y0 = syy + shh / 2 - 1.5
        arrow((sxx + sww / 2 + .3, y0), (pxx, y - R - .1), conn='angle,angleA=0,angleB=90,rad=2')
    else:
        assert sxx - sww / 2 + .5 < pxx < sxx + sww / 2 - .5, (name, pxx)
        y0 = syy + shh / 2 + .3
        arrow((pxx, y0), (pxx, y - R - .1))
    note(pxx + .7, (y0 + y - R) / 2, 'up', size=6.5, color='#5F6368', ha='left', va='center')
    arrow((ex + ew / 2 + .3, ey), (pxx - R - .1, y))
    arrow((pxx + R + .1, y), (x - w / 2 - .3, y))
    box(x, y, w, h, DEC, name)
    note(x, y - h / 2 - .8, f'${FEAT[2 - k]}{{\\times}}8$, {SCALE[2 - k]}', ha='center', va='top')
    dec.append((x, y, w, h))
    src = (x, y, w, h)

d1x, d1y, d1w, _ = dec[2]
hx = d1x + d1w / 2 + 3.0 + 6.5
box(hx, d1y, 13, 10, '#FFFFFF', '$\\Sigma_g$, 1$\\times$1\n$\\times$10, up', size=7.5, edge=st.OURS, lw=.8)
arrow((d1x + d1w / 2 + .1, d1y), (hx - 6.5 - .1, d1y), color=st.OURS, lw=.8)
mx0, mx1 = hx - 7.5, hx + 7.5
ax.imshow(np.stack([mask * 255] * 3, -1).astype(np.uint8), extent=(mx0, mx1, 58, 73), zorder=1)
ax.add_patch(Rectangle((mx0, 58), 15, 15, fc='none', ec=st.OURS, lw=.8))
arrow((hx, d1y + 5 + .1), (hx, 57.8), color=st.OURS, lw=.8)
note(mx0 - 1.5, 65.5, 'Predicted\nmask', size=7.5, color=st.TEXT, ha='right', va='center', linespacing=1.2)
assert mx1 < W - .3, mx1

for x, y, w, h in (enc[3], dec[0], dec[1]):
    ya = y - h / 2 + 1.6
    arrow((x + w / 2 + .3, ya), (x + w / 2 + 4.3, ya), color=AUX, lw=.6, dashed=True, ms=4.5)
    note(x + w / 2 + 4.8, ya, 'aux.', size=6.5, color=AUX, ha='left', va='center')

renderer = fig.canvas.get_renderer()

def text_mm(s, size):
    tx = ax.text(0, -50, s, fontsize=size)
    bb = tx.get_window_extent(renderer)
    tx.remove()
    return bb.width / fig.dpi * 25.4

ly, SYM, PAD, SEP = 9.6, 4.4, 1.0, 4.0
items = [('box', ENC, 'encoder block'), ('box', DEC, 'decoder block'), ('plus', None, 'addition'),
         ('aux', None, 'auxiliary head, training only')]
spans = [SYM + PAD + text_mm(s, 7) for _, _, s in items]
x0 = (W - sum(spans) - SEP * (len(items) - 1)) / 2
for (kind, fill, label), span in zip(items, spans):
    if kind == 'box':
        box(x0 + SYM / 2, ly, SYM, 3.2, fill, round_=.4)
    elif kind == 'plus':
        plus(x0 + SYM / 2, ly, 1.3)
    else:
        arrow((x0, ly), (x0 + SYM, ly), color=AUX, lw=.6, dashed=True, ms=4.5)
    note(x0 + SYM + PAD, ly, label, va='center', color=st.TEXT)
    x0 += span + SEP
for y, s in ((5.6, '$c{\\times}8$: $c$ features in 8 orientations.  pool: 2$\\times$2 max pooling.  '
                   'up: 1$\\times$1 RR-Conv, bilinear $\\times$2 upsampling.'),
             (2.0, '$\\Sigma_g$: sum over orientations.  Every block holds RR-Conv layers with BatchNorm shared across the '
                   'orientations.')):
    assert text_mm(s, 6.5) < W - 4, (s, text_mm(s, 6.5))
    note(W / 2, y, s, size=6.5, ha='center', va='center')
print('extent: stem', sx, 'E1', enc[0][0], 'E4', enc[3][0], 'D1 right', d1x + d1w / 2, 'head right', hx + 6.5, 'mask', mx0, mx1)
st.save_exact(fig, out)
print('saved', out, 'pred pixels', int(mask.sum()))
