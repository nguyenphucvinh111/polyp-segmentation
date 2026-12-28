import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as st

st.apply()
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

JETSON = ['polyporient', 'edanet_orig', 'espnetv2_orig', 'nanonet_orig', 'mkunet', 'tinyunet']
SKIP = {'edanet_eq'}
PRETRAINED = {'pranet'}
BOXED = {'dhrnet', 'fast_scnn', 'enet_orig', 'egeunet_orig'}

def read(table, jetson):
    rows = {}
    with open(table, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['registry'] in SKIP:
                continue
            params = float(r['params'].split('M')[0]) if 'M' in r['params'] else float(r['params']) / 1e6
            rows[r['registry']] = dict(params=params, gmacs=float(r['GMACs_352']), dice=float(r['Mean_mDice']))
    with open(jetson, encoding='utf-8') as f:
        latency = {r['model']: float(r['latency_ms_median']) for r in csv.DictReader(f) if r['precision'] == 'fp16'}
    for m in JETSON:
        rows[m]['latency'] = latency[m]
    return rows

def front(points):
    best, out = -np.inf, []
    for x, y, m in sorted(points):
        if y > best:
            out.append((x, y, m)); best = y
    return out

def panel(ax, rows, key, models, xlabel, title, offsets, ticks):
    pts = [(rows[m][key], rows[m]['dice'], m) for m in models]
    f = front(pts)
    for (x0, y0, _), (x1, y1, _) in zip(f, f[1:]):
        ax.plot([x0, x1, x1], [y0, y0, y1], ls=(0, (3, 2)), lw=.7, color=st.FRONT, zorder=1)
    for x, y, m in pts:
        ours = m == 'polyporient'
        ax.scatter(x, y, s=40 if ours else 16, marker='D' if ours else 'o', color=st.OURS if ours else st.OTHER,
                   edgecolors='white', linewidths=.6, zorder=3)
        name = st.NAMES[m] + (r'$^\dagger$' if m in PRETRAINED else '')
        dx, dy, ha = offsets.get(m, (4, 2, 'left'))
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                    fontsize=7.5 if not ours else 8, color=st.TEXT, fontweight='bold' if ours else None,
                    bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none') if m in BOXED else None)
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xlabel(xlabel); ax.set_title(title, pad=4)
    ax.grid(True, which='major'); ax.set_axisbelow(True)
    return [m for _, _, m in f]

def legend(ax):
    ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    rows = [('D', st.OURS, 40, 'PolypOrient'), ('o', st.OTHER, 16, 'other networks'),
            ('front', None, 0, 'Pareto front: no other network is\nboth cheaper and more accurate'),
            ('text', None, 0, '$^\\dagger$ImageNet-pretrained encoder; all other\nnetworks trained from scratch'),
            ('text', None, 0, '(c): the six networks deployed on the\nJetson Orin Nano')]
    y = .9
    for kind, colour, size, label in rows:
        if kind in ('D', 'o'):
            ax.scatter(.07, y, s=size, marker=kind, color=colour, edgecolors='white', linewidths=.6)
        elif kind == 'front':
            ax.plot([.02, .12], [y, y], ls=(0, (3, 2)), lw=.7, color=st.FRONT)
        ax.text(.17 if kind != 'text' else .02, y, label, va='center', fontsize=7.5, color=st.TEXT, linespacing=1.25)
        y -= .2 if '\n' in label else .14

def main():
    table, jetson, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rows = read(table, jetson)
    allm = list(rows)
    fig = plt.figure(figsize=(st.TEXT_MM / 25.4, 118 / 25.4))
    gs = fig.add_gridspec(2, 2, wspace=.27, hspace=.42, left=.075, right=.985, top=.955, bottom=.085)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]
    left, right = (-4, 2, 'right'), (4, 2, 'left')
    fa = panel(axes[0], rows, 'params', allm, 'Parameters (M, log scale)', '(a) Accuracy versus model size', {
        'polyporient': (0, 8, 'center'), 'pranet': (-5, 0, 'right'), 'unet': (0, -7, 'center'),
        'cmunext': (0, 6, 'center'), 'edanet_orig': (-3, 8, 'right'), 'enet_orig': (-4, 5, 'right'),
        'mkunet': (-4, -5, 'right'), 'tinyunet': (4, -3, 'left'), 'espnetv2_orig': (4, 0, 'left'),
        'fast_scnn': (4, 0, 'left'), 'nanonet_orig': (-4, 0, 'right'), 'malunet': (4, 4, 'left'),
        'egeunet_orig': (4, -3, 'left'), 'dhrnet': (3, 7, 'left')}, [.05, .2, .5, 1, 2, 5, 10, 30])
    fb = panel(axes[1], rows, 'gmacs', allm, 'GMACs per 352$\\times$352 frame (log scale)', '(b) Accuracy versus operation count', {
        'polyporient': (-6, 4, 'right'), 'pranet': (4, 0, 'left'), 'unet': (0, -7, 'center'),
        'cmunext': (0, 6, 'center'), 'edanet_orig': (0, 6, 'center'), 'enet_orig': (0, -6, 'center'),
        'mkunet': (-4, 0, 'right'), 'tinyunet': (4, -3, 'left'), 'espnetv2_orig': (4, 0, 'left'),
        'fast_scnn': (4, 0, 'left'), 'nanonet_orig': (4, 0, 'left'), 'malunet': (4, 4, 'left'),
        'egeunet_orig': (4, -3, 'left'), 'dhrnet': (3, 7, 'left')}, [.1, .3, 1, 3, 10, 30, 100])
    fc = panel(axes[2], rows, 'latency', JETSON, 'FP16 engine latency on the Jetson (ms, log scale)', '(c) Accuracy versus embedded latency', {
        'polyporient': (5, 0, 'left'), 'edanet_orig': (4, 0, 'left'), 'espnetv2_orig': (4, 0, 'left'),
        'nanonet_orig': (4, 0, 'left'), 'mkunet': (4, 0, 'left'), 'tinyunet': (-4, -4, 'right')}, [2, 3, 5, 10, 20])
    for ax in axes:
        ax.set_ylabel('Macro Dice')
    axes[0].set_xlim(.035, 60); axes[1].set_xlim(.09, 180); axes[2].set_xlim(1.7, 25)
    for ax in axes[:2]:
        ax.set_ylim(.38, .88)
    axes[2].set_ylim(.53, .87)
    axes[2].yaxis.set_major_locator(FixedLocator([.6, .7, .8]))
    legend(fig.add_subplot(gs[1, 1]))
    st.save_exact(fig, out / 'fig_pareto.pdf')
    plt.close(fig)
    print('fronts:', {k: [st.NAMES[m] for m in v] for k, v in (('params', fa), ('gmacs', fb), ('latency', fc))})
    print('values:', {st.NAMES[m]: {k: round(v, 4) for k, v in r.items()} for m, r in rows.items()})

if __name__ == '__main__':
    main()
