import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as st

st.apply()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OURS, PRETRAINED, CONTROL = 'polyporient', 'pranet', {'edanet_eq'}
GAP = .045

def spread(ys, gap=GAP):
    out = list(ys)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    shift = (sum(out) - sum(ys)) / len(out)
    return [y - shift for y in out]

def panel(ax, table, title):
    t = table[(table.metric == 'mDice') & ~table.model.isin(CONTROL)]
    cols = [c for c in t.columns if c.startswith('C')] + ['Mean']
    mean = t.groupby('model')[cols].mean()
    std = t.groupby('model')[cols].std(ddof=1)
    x = {c: i + (.6 if c == 'Mean' else 0) for i, c in enumerate(cols)}
    scratch = [m for m in mean.index if m not in (OURS, PRETRAINED)]
    for c in cols:
        ax.scatter([x[c]] * len(scratch), mean.loc[scratch, c], s=14, color=st.OTHER, alpha=.8, linewidths=0, zorder=2)
        ax.scatter([x[c]], [mean.loc[PRETRAINED, c]], s=24, marker='s', facecolor='white', edgecolor=st.OTHER,
                   linewidths=.9, zorder=3)
        ax.errorbar(x[c], mean.loc[OURS, c], yerr=std.loc[OURS, c] if np.isfinite(std.loc[OURS, c]) else None,
                    fmt='D', ms=5, color=st.OURS, mec='white', mew=.6, elinewidth=.8, capsize=2, zorder=4)
    best = mean.loc[scratch, 'Mean'].idxmax()
    labelled = sorted([OURS, PRETRAINED, best], key=lambda m: mean.loc[m, 'Mean'])
    ys = spread([mean.loc[m, 'Mean'] for m in labelled])
    for m, y in zip(labelled, ys):
        name = st.NAMES.get(m, m) + (r'$^\dagger$' if m == PRETRAINED else '')
        ax.annotate(name, (x['Mean'], mean.loc[m, 'Mean']), xytext=(x['Mean'] + .32, y), textcoords='data', va='center',
                    fontsize=7, color=st.TEXT, fontweight='bold' if m == OURS else None,
                    arrowprops=dict(arrowstyle='-', color='#9AA0A6', lw=.5, shrinkA=0, shrinkB=2.5))
    ax.axvline((x[cols[-2]] + x['Mean']) / 2, color='#BBBBBB', lw=.6, ls=(0, (2, 2)))
    ax.set_xticks([x[c] for c in cols]); ax.set_xticklabels(cols)
    ax.set_xlim(-.5, x['Mean'] + 2.4)
    ax.set_title(title, pad=4)
    ax.grid(True, axis='y'); ax.set_axisbelow(True)

def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(st.SUP_MM / 25.4, 70 / 25.4), sharey=True,
                             gridspec_kw=dict(wspace=.1, left=.065, right=.985, top=.92, bottom=.2))
    panel(axes[0], pd.read_csv(res / 'polypgen_by_run_positive.csv'), '(a) Frames with a polyp (1,411)')
    panel(axes[1], pd.read_csv(res / 'polypgen_by_run.csv'), '(b) All frames (1,536)')
    axes[0].set_ylabel('Dice'); axes[0].set_ylim(.12, .95)
    handles = [Line2D([], [], marker='D', ls='', color=st.OURS, mec='white', mew=.6, ms=5, label='PolypOrient'),
               Line2D([], [], marker='s', ls='', mfc='white', mec=st.OTHER, mew=.9, ms=4.5, label=r'PraNet$^\dagger$ (ImageNet-pretrained)'),
               Line2D([], [], marker='o', ls='', color=st.OTHER, alpha=.8, ms=3.8, label='Baselines trained from scratch')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(.5, 0))
    st.save_exact(fig, out / 'fig_polypgen_centres.pdf')
    plt.close(fig)
    print('written', out / 'fig_polypgen_centres.pdf')

if __name__ == '__main__':
    main()
