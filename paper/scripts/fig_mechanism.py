import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as st

st.apply()
import matplotlib.pyplot as plt

data, out = Path(sys.argv[1]), Path(sys.argv[2])
rd = lambda p: list(csv.DictReader(open(p, encoding='utf-8')))
layers, nets, views = rd(data / 'measure' / 'motion_layers.csv'), rd(data / 'measure' / 'motion.csv'), rd(data / 'measure' / 'views.csv')
OURS = 'polyporient'
ACI = {OURS, 'edanet_eq', 'polyporient_abl_no_rr', 'polyporient_abl_no_fov', 'polyporient_abl_c4', 'polyporient_abl_global_std',
       'polyporient_abl_no_rr_wide'}
LIGHT = '#B8BBBF'

fig = plt.figure(figsize=(st.TEXT_MM / 25.4, 112 / 25.4))
gs = fig.add_gridspec(2, 2, wspace=.3, hspace=.45, left=.085, right=.985, top=.955, bottom=.08)
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]

ax = axes[0]
f = np.array([float(r['formula']) for r in layers]); c = np.array([float(r['cosine']) for r in layers])
own = np.array([r['model'] == OURS for r in layers])
ax.plot([0, 1], [0, 1], color='#999999', lw=.6, ls=(0, (3, 2)), zorder=1)
ax.scatter(f[~own], c[~own], s=7, color=LIGHT, linewidths=0, zorder=2)
ax.scatter(f[own], c[own], s=9, color=st.OURS, linewidths=0, zorder=3)
r = np.corrcoef(f, c)[0, 1]
ax.text(.04, .96, f'{len(f)} kernels, {len({x["model"] for x in layers})} networks\nPearson $r$ = {r:.3f}',
        transform=ax.transAxes, va='top', fontsize=7.5, color=st.TEXT)
ax.text(.37, .27, 'PolypOrient', fontsize=7.5, color=st.OURS, fontweight='bold')
ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel='Predicted cosine, Eq. (5)', ylabel='Measured cosine to the initial kernel')
ax.set_title('(a) Kernel motion, every kernel', loc='left')
ax.grid(True, lw=.4)

ax = axes[1]
total = 163 * sum((1e-4 * .1 ** (e // 50)) ** 2 for e in range(1, 101))
s = np.logspace(np.log10(.002), np.log10(.3), 200)
ax.plot(s, (1 + total / s ** 2) ** -.5, color='#999999', lw=.8, ls=(0, (3, 2)), zorder=1)
ax.text(.97, .04, 'dashed: Eq. (5), 100 epochs', transform=ax.transAxes, ha='right', fontsize=7, color='#666666')
LABEL = {'unet': 'U-Net', 'malunet': 'MALUNet,\nEGE-UNet,\nDHR-Net', 'edanet_orig': 'EDANet',
         'edanet_eq': 'EDANet + ACI', 'polyporient_abl_no_aci': 'PolypOrient\nw/o ACI', OURS: 'PolypOrient'}
PLACE = {'unet': (.0105, .55), 'malunet': (.07, .62), 'edanet_orig': (.0023, .97), 'edanet_eq': (.0045, .2),
         'polyporient_abl_no_aci': (.0023, .80), OURS: (.0045, .45)}
for n in nets:
    m, x, y = n['model'], float(n['init_std']), float(n['cosine'])
    if m.startswith('polyporient_abl_') and m != 'polyporient_abl_no_aci':
        continue
    ours = m in (OURS, 'polyporient_abl_no_aci')
    ax.scatter(x, y, s=28 if ours else 16, marker='D' if ours else 'o', zorder=3,
               color=st.OURS if m == OURS else 'white' if ours else st.OTHER,
               edgecolors=st.OURS if ours else st.OTHER, linewidths=.9 if ours else 0)
    if m in LABEL:
        ax.annotate(LABEL[m], (x, y), xytext=PLACE[m], fontsize=7, color=st.TEXT, va='center',
                    fontweight='bold' if m == OURS else None,
                    arrowprops=dict(arrowstyle='-', lw=.4, color='#888888', shrinkA=1, shrinkB=2.5))
ax.set_xscale('log')
ax.set(xlim=(.002, .3), ylim=(0, 1.04), xlabel=r'Initial weight scale $\sigma$ (log scale)', ylabel='Measured cosine (network mean)')
ax.set_title('(b) Kernel motion, per network', loc='left')
ax.grid(True, lw=.4)

ax = axes[2]
V = {r['model']: r for r in views if r['check'] == 'ok'}
KEYS = [('turn 90/180/270', '$90\\!^\\circ$\nturns'), ('turn 15/30/45', '15' + st.NDASH + '$45\\!^\\circ$\nturns'), ('flip (4)', 'flips')]
SHOW = [(OURS, 'PolypOrient', st.OURS, 'D', st.OURS),
        ('polyporient_abl_c4', '4 orientations', st.OURS, 'D', 'white'),
        ('polyporient_abl_no_rr_wide', 'indep., same width', st.OTHER, 'o', 'white'),
        ('polyporient_abl_no_rr', 'indep., same params', st.OTHER, 'o', st.OTHER),
        ('edanet_orig', 'EDANet', LIGHT, 's', LIGHT), ('mkunet', 'MK-UNet', LIGHT, '^', LIGHT)]
width = .62
for j, (m, label, colour, marker, face) in enumerate(SHOW):
    xs = [i - width / 2 + width * j / (len(SHOW) - 1) for i in range(len(KEYS))]
    ys = [float(V[m][k + ' agreement']) for k, _ in KEYS]
    ax.scatter(xs, ys, s=26 if m == OURS else 18, marker=marker, facecolors=face, edgecolors=colour, linewidths=.9,
               zorder=3, label=label)
ax.set_xticks(range(len(KEYS)), [t for _, t in KEYS])
ax.set(xlim=(-.55, len(KEYS) - .45), ylim=(.87, 1.005), ylabel='Agreement with untransformed (Dice)')
ax.set_title('(c) Consistency on validation images', loc='left')
ax.grid(True, axis='y', lw=.4)
handles, labels = ax.get_legend_handles_labels()
lax = fig.add_subplot(gs[1, 1]); lax.axis('off')
lax.legend(handles, labels, loc='center left', fontsize=7.5, frameon=False, handletextpad=.4, labelspacing=.7,
           title='(c) networks', title_fontsize=7.5, alignment='left', borderaxespad=0)
st.save_exact(fig, out)
print('wrote', out)
