import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as st

st.apply()
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

repo, data, ckpt, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(repo))
import models

models.list_models()
from models.polyporient import orientation_tables
from utils.dataloader import TestDataset

state = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
w = state['stem.0.weight']
flat = w.reshape(-1, 9)
pick = int(flat.norm(dim=1).argmax())
base = flat[pick].numpy()
_, position = orientation_tables()
turned = [base[position[g].numpy()].reshape(3, 3) for g in range(8)]
lim = float(np.abs(base).max())

NAME = 'cju31w6goazci0799n014ly1q.png'
folder = data / 'TestDataset' / 'Kvasir'
ds = TestDataset(str(folder / 'images'), str(folder / 'masks'), 352)
img = Image.open(folder / 'images' / NAME).convert('RGB')
x = ds.transform(img)
fov = (x.amax(0) > -1.6).numpy()
thumb = np.asarray(img.resize((352, 352), Image.BILINEAR))

W, H = 136, 53
fig = plt.figure(figsize=(W / 25.4, H / 25.4))

def mm(x0, y0, w, h):
    return [x0 / W, y0 / H, w / W, h / H]

TITLE = dict(fontsize=8, ha='left', va='baseline', color=st.TEXT)

norm = TwoSlopeNorm(0, -lim, lim)
side, gap_x, gap_y = 9.6, 1.6, 6.2
for g in range(8):
    r, c = divmod(g, 4)
    ax = fig.add_axes(mm(1 + c * (side + gap_x), 31.0 - r * (side + gap_y), side, side))
    ax.imshow(turned[g], cmap='RdBu_r', norm=norm)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(.5); s.set_color('#3C4043')
    exact = g % 2 == 0
    ax.set_title(f'${45 * g}\\!^\\circ$' + ('' if exact else '*'), fontsize=7.5, pad=1.5,
                 color=st.TEXT if exact else '#5F6368')
cax = fig.add_axes(mm(1 + 4 * side + 3 * gap_x + 1.4, 15.0, 1.3, 25))
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r'), cax=cax)
cb.set_ticks([-lim, 0, lim]); cb.set_ticklabels([f'${-lim:.2f}$', '$0$', f'${lim:.2f}$'])
cb.ax.tick_params(labelsize=6.5, length=1.5, pad=1)
cb.outline.set_linewidth(.4)
fig.text(1 / W, 48.5 / H, '(a) One kernel in 8 orientations', **TITLE)
fig.text(1 / W, 3.2 / H, '*ring shift, not an exact rotation', fontsize=7, color='#5F6368', ha='left', va='baseline')

ax = fig.add_axes(mm(64, 8.8, 34, 34))
rel = (np.arange(8)[None] - np.arange(8)[:, None]) % 8
shade = np.where(rel == 0, 1.0, 0.0)
ax.imshow(shade, cmap='Reds', vmin=0, vmax=4, aspect='equal')
for g in range(8):
    for h in range(8):
        ax.text(h, g, f'{rel[g, h]}', ha='center', va='center', fontsize=7, color=st.TEXT)
ax.set_xticks(range(8)); ax.set_yticks(range(8))
ax.set_xticklabels(range(8), fontsize=7); ax.set_yticklabels(range(8), fontsize=7)
ax.set_xlabel('input orientation $h$', fontsize=7.5, labelpad=1.5)
ax.set_ylabel('output orientation $g$', fontsize=7.5, labelpad=1.5)
ax.tick_params(length=0, pad=1.5)
for s in ax.spines.values():
    s.set_visible(True); s.set_linewidth(.5)
ax.set_xticks(np.arange(-.5, 8), minor=True); ax.set_yticks(np.arange(-.5, 8), minor=True)
ax.grid(which='minor', color='white', lw=.8); ax.tick_params(which='minor', length=0)
fig.text(56.5 / W, 48.5 / H, '(b) Base kernel $r$ from $h$ to $g$', **TITLE)

ax = fig.add_axes(mm(101.5, 20, 16, 16))
ax.imshow(thumb)
ax.contour(fov.astype(float), levels=[.5], colors=[st.OURS], linewidths=.8)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel('frame and\nFoV boundary', fontsize=7, labelpad=2, linespacing=1.1)
ax = fig.add_axes(mm(119, 20, 16, 16))
ax.imshow(fov, cmap='gray', vmin=0, vmax=1)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(True); s.set_linewidth(.5)
ax.set_xlabel(f'FoV mask\n{100 * fov.mean():.0f}% of pixels', fontsize=7, labelpad=2, linespacing=1.1)
fig.text(101.5 / W, 48.5 / H, '(c) Field-of-view mask', **TITLE)

st.save_exact(fig, out)
print('saved', out, 'kernel', pick, 'fov', fov.mean())
