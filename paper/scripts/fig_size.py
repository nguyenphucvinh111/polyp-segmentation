import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as st

st.apply()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SHOW = [('pranet', 'PraNet$^\\dagger$', '#3C4043', '--', 's'), ('unet', 'U-Net', st.OTHER, '-', 'P'),
        ('edanet_orig', 'EDANet', st.OTHER, '-', 'o'), ('mkunet', 'MK-UNet', st.OTHER, '-', '^'),
        ('tinyunet', 'TinyU-Net', st.OTHER, '-', 'v'), ('polyporient', 'PolypOrient', st.OURS, '-', 'D')]
OFFSET = dict(zip([s[0] for s in SHOW], (-.15, -.09, -.03, .03, .09, .15)))
LEGEND = ['polyporient', 'mkunet', 'tinyunet', 'edanet_orig', 'pranet', 'unet']

def style(name, colour, ls, mk):
    ours = name == 'polyporient'
    return dict(color=colour, ls=ls, lw=1.5 if ours else 1.0, marker=mk, ms=4.0, mfc=colour if ours else 'white',
                mew=.8)

def panel(ax, path, title, unit):
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    edges = None
    for name, label, colour, ls, mk in SHOW:
        r = sorted((x for x in rows if x['model'] == name), key=lambda x: int(x['quintile']))
        q = [int(x['quintile']) for x in r]
        m = [float(x['mean']) for x in r]
        lo = [float(x['mean']) - float(x['ci_low']) for x in r]
        hi = [float(x['ci_high']) - float(x['mean']) for x in r]
        ax.errorbar([v + OFFSET[name] for v in q], m, yerr=[lo, hi], capsize=1.4, elinewidth=.6,
                    zorder=3 if name == 'polyporient' else 2, **style(name, colour, ls, mk))
        edges = [(float(x['low_edge']), float(x['high_edge']), int(x['n'])) for x in r]
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels([f'Q{k + 1}\n{100 * a:.1f}{st.NDASH}{100 * b:.1f}%\nn = {n}' for k, (a, b, n) in enumerate(edges)],
                       fontsize=7)
    ax.set_xlim(.6, 5.4)
    ax.set_title(title, pad=4, fontsize=8, loc='left')
    ax.set_xlabel(f'Polyp area relative to image area, quintiles of the {unit}', fontsize=7.5)
    ax.grid(axis='y'); ax.set_axisbelow(True)
    return edges

def main():
    bench, pg, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    fig, axes = plt.subplots(2, 1, figsize=(st.TEXT_MM / 25.4, 130 / 25.4), sharey=True,
                             gridspec_kw=dict(hspace=.62, left=.075, right=.985, top=.915, bottom=.155))
    a = panel(axes[0], bench, '(a) Five test sets, 798 images', 'test images')
    b = panel(axes[1], pg, '(b) PolypGen, 1,411 frames with a polyp', 'frames')
    for ax in axes:
        ax.set_ylabel('Mean Dice')
    axes[0].set_ylim(.33, .95)
    spec = {s[0]: s for s in SHOW}
    handles = [Line2D([], [], label=spec[n][1], **style(n, *spec[n][2:])) for n in LEGEND]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53, 1.0), ncol=len(handles), frameon=False,
               fontsize=7.5, handlelength=1.9, handletextpad=.5, columnspacing=1.1, borderaxespad=.2)
    fig.text(.985, .012, 'Bars: 95% bootstrap intervals over the images of each quintile.  $^\\dagger$ImageNet-pretrained encoder.',
             fontsize=7, ha='right', va='baseline', color='#444444')
    st.save_exact(fig, out)
    print('saved', out, a, b)

if __name__ == '__main__':
    main()
