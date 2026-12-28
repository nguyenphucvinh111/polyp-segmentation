import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
EXTRA, SUP = ROOT / 'data' / 'extra', ROOT / 'supplementary' / 'tables'
SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')
SHORT = dict(zip(SETS, ('CVC-300', 'ClinicDB', 'ColonDB', 'ETIS', 'Kvasir')))
OURS = 'polyporient'
NAME = {'unet': 'U-Net', 'pranet': 'PraNet$^\\dagger$', 'cmunext': 'CMUNeXt', 'fast_scnn': 'Fast-SCNN',
        'nanonet_orig': 'NanoNet-A', 'espnetv2_orig': 'ESPNetv2', 'enet_orig': 'ENet', 'edanet_orig': 'EDANet',
        'tinyunet': 'TinyU-Net', 'mkunet': 'MK-UNet', 'malunet': 'MALUNet', 'egeunet_orig': 'EGE-UNet', 'dhrnet': 'DHR-Net',
        OURS: 'PolypOrient'}
BASELINES = [n for n in NAME if n != OURS]
LATE = ['dhrnet']
MET = {'BF1': ('BF1', 3, 1), 'BIoU': ('Boundary IoU', 3, 1), 'HD95': ('HD95 (px)', 1, -1), 'ASSD': ('ASSD (px)', 1, -1)}
RULES = {'mm': 'Min--max', 'fx': 'Fixed 0.5', 'va': 'Validated'}
MINUS = '$-$'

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

def rd(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)

def sgn(v, d):
    s = f'{v:+.{d}f}'
    return (MINUS + s[1:]) if s[0] == '-' else s[1:]

def pv(p):
    return '$<$0.001' if p < .001 else f'{p:.3f}'

def table(path, lines):
    text = '\n'.join(lines) + '\n'
    path.write_text(text, encoding='utf-8')

complexity = {r['model']: r for r in rd(ROOT / 'data' / 'measure' / 'complexity.csv')}
ORDER = sorted(BASELINES, key=lambda n: int(complexity[n]['params'])) + [OURS]
X, keys = {}, None
for n in ORDER:
    rows = rd(EXTRA / f'{n}.csv')
    k = [(r['dataset'], r['image']) for r in rows]
    keys = keys or k
    assert k == keys and len(k) == 798, n
    X[n] = {c: np.array([float(r[c]) for r in rows]) for c in rows[0] if c not in ('model', 'dataset', 'image')}
ds = np.array([d for d, _ in keys])
IN = {s: ds == s for s in SETS}
VAL = {n: json.load(open(EXTRA / f'val_{n}.json', encoding='utf-8')) for n in ORDER}
summary = dict(n_images=len(keys))

per_image = {n: {(r['dataset'], r['image']): float(r['dice']) for r in rd(ROOT / 'data' / 'per_image_dice' / f'{n}.csv')}
             for n in ORDER}
summary['max_abs_dice_gap'] = max(float(np.max(np.abs(X[n]['dice_mm'] - np.array([per_image[n][k] for k in keys])))) for n in ORDER)
summary['empty_minmax_masks'] = {n: int((X[n]['area_mm'] == 0).sum()) for n in ORDER}

B, brows = {}, []
for n in ORDER:
    for m in MET:
        v = [(float(X[n][m][IN[s]].mean()), float(X[n][m][IN[s]].std(ddof=1))) for s in SETS]
        mu = [a for a, _ in v]
        B[n, m] = dict(sets=v, macro=float(np.mean(mu)), macro_sd=float(np.std(mu, ddof=1)))
        brows += [dict(model=n, metric=m, dataset=s, mean=a, sd=b) for s, (a, b) in zip(SETS, v)]
        brows.append(dict(model=n, metric=m, dataset='Macro', mean=B[n, m]['macro'], sd=B[n, m]['macro_sd']))
write_csv(EXTRA / 'boundary_summary.csv', brows)
tests = []
for scope in ('all', 'both_dice_ge_0.5'):
    for m, (_, _, sg) in MET.items():
        part = []
        for b in BASELINES:
            keep = np.ones(len(keys), bool) if scope == 'all' else (X[b]['dice_mm'] >= .5) & (X[OURS]['dice_mm'] >= .5)
            x = sg * (X[OURS][m] - X[b][m])
            obs, lo, hi, p = paired_tests({s: x[IN[s] & keep] for s in SETS})
            part.append(dict(scope=scope, metric=m, baseline=b, n=int(keep.sum()), gain=obs, low=lo, high=hi, p=p))
        for r, q in zip(part, holm([r['p'] for r in part])):
            r['p_holm13'] = float(q)
        tests += part
write_csv(EXTRA / 'boundary_tests.csv', tests)
T = {(r['scope'], r['metric'], r['baseline']): r for r in tests}
summary['boundary'] = {n: {m: B[n, m] for m in MET} for n in ORDER}
summary['boundary_tests'] = {f"{r['scope']}|{r['metric']}|{r['baseline']}": r for r in tests}
scratch = [b for b in BASELINES if b != 'pranet']
for m, (_, _, sg) in MET.items():
    rank = sorted(ORDER, key=lambda n: -sg * B[n, m]['macro'])
    best_s = max(scratch, key=lambda n: sg * B[n, m]['macro'])
    summary.setdefault('boundary_rank', {})[m] = dict(order=rank, ours_rank=rank.index(OURS) + 1, best_scratch=best_s)
    print(f"{m:5s} macro: PolypOrient {B[OURS, m]['macro']:.4f} (rank {rank.index(OURS) + 1}), PraNet {B['pranet', m]['macro']:.4f}, "
          f"best scratch {best_s} {B[best_s, m]['macro']:.4f}; vs best scratch "
          f"{T['all', m, best_s]['gain']:+.4f} [{T['all', m, best_s]['low']:+.4f}, {T['all', m, best_s]['high']:+.4f}] p_holm {T['all', m, best_s]['p_holm13']:.4f}; "
          f"vs PraNet {T['all', m, 'pranet']['gain']:+.4f} [{T['all', m, 'pranet']['low']:+.4f}, {T['all', m, 'pranet']['high']:+.4f}] p_holm {T['all', m, 'pranet']['p_holm13']:.4f}")
    for b in (best_s, 'pranet'):
        r = T['both_dice_ge_0.5', m, b]
        print(f"      both Dice>=0.5 vs {b}: n {r['n']} {r['gain']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] p_holm {r['p_holm13']:.4f}")

mrows = []
for n in ORDER:
    r = dict(model=n, tau=VAL[n]['tau'], val_at_tau=VAL[n]['val_dice_at_tau'], val_at_05=VAL[n]['val_dice_at_05'],
             within_0001_low=VAL[n]['within_0001'][0], within_0001_high=VAL[n]['within_0001'][1])
    for k in RULES:
        r[f'macro_{k}'] = float(np.mean([X[n][f'dice_{k}'][IN[s]].mean() for s in SETS]))
        r[f'empty_{k}'] = int((X[n][f'area_{k}'] == 0).sum())
    for k in ('fx', 'va'):
        obs, lo, hi, p = paired_tests({s: (X[n][f'dice_{k}'] - X[n]['dice_mm'])[IN[s]] for s in SETS})
        r |= {f'{k}_minus_mm': obs, f'{k}_low': lo, f'{k}_high': hi, f'{k}_p': p}
    mrows.append(r)
write_csv(EXTRA / 'maskrule.csv', mrows)
M = {r['model']: r for r in mrows}
summary['maskrule'] = M
rank = {k: sorted(ORDER, key=lambda n: -M[n][f'macro_{k}']) for k in RULES}
summary['maskrule_rank'] = rank
summary['maskrule_max_abs_change'] = max(abs(M[n][f'macro_{k}'] - M[n]['macro_mm']) for n in ORDER for k in ('fx', 'va'))
for n in ORDER:
    r = M[n]
    print(f"{n:15s} tau {r['tau']:.2f} val {r['val_at_tau']:.4f}/{r['val_at_05']:.4f}  test mm {r['macro_mm']:.4f} fx {r['macro_fx']:.4f} "
          f"va {r['macro_va']:.4f}  empty fx {r['empty_fx']} va {r['empty_va']}  va-mm {r['va_minus_mm']:+.4f} [{r['va_low']:+.4f}, {r['va_high']:+.4f}]")
print('rank unchanged:', {k: rank[k] == rank['mm'] for k in RULES}, ' max |change| %.4f' % summary['maskrule_max_abs_change'])

D = {(r['dataset'], r['image']): r for r in rd(EXTRA / 'descriptors.csv')}
desc = {f: np.array([float(D[k][f]) for k in keys]) for f in ('polyp_contrast', 'specular', 'gt_frac')}
assert np.allclose(desc['gt_frac'], X[OURS]['gt_frac'], atol=1e-6)
ok = ~np.isnan(desc['polyp_contrast'])
summary['image_missing_contrast'] = [keys[i] for i in np.flatnonzero(~ok)]
rank_ = stats.rankdata
G = (ds[ok][:, None] == np.array(SETS)[None]).astype(float)
srows, cut = [], {}
rng = np.random.default_rng(0)
for group in ([n for n in ORDER if n not in LATE], LATE):
    for f, other in (('polyp_contrast', 'specular'), ('specular', 'polyp_contrast')):
        v = desc[f][ok]
        c = np.quantile(v, [1 / 3, 2 / 3]); t = np.digitize(v, c, right=True); cut[f] = c.tolist()
        cov = np.column_stack([G, rank_(desc['gt_frac'][ok]), rank_(desc[other][ok])])
        res = lambda y: y - cov @ np.linalg.lstsq(cov, y, rcond=None)[0]
        for n in group:
            y = X[n]['dice_mm'][ok]
            r = dict(descriptor=f, model=n, n=int(ok.sum()), cut_low=c[0], cut_high=c[1],
                     spearman=float(stats.spearmanr(v, y)[0]), partial=float(np.corrcoef(res(rank_(v)), res(rank_(y)))[0, 1]))
            for q, lab in enumerate(('low', 'mid', 'high')):
                yy = y[t == q]; b = yy[rng.integers(0, len(yy), (10000, len(yy)))].mean(1)
                r |= {f'{lab}_n': int((t == q).sum()), f'{lab}_dice': float(yy.mean()), f'{lab}_lo': float(np.percentile(b, 2.5)),
                      f'{lab}_hi': float(np.percentile(b, 97.5)), f'{lab}_median_area_pct': float(100 * np.median(desc['gt_frac'][ok][t == q]))}
            srows.append(r)
write_csv(EXTRA / 'image_strata.csv', srows)
I = {(r['descriptor'], r['model']): r for r in srows}
summary['image'] = {f'{d}|{n}': r for (d, n), r in I.items()}
summary['image_cuts'] = cut
for f in ('polyp_contrast', 'specular'):
    for n in (OURS, 'pranet', 'unet', 'edanet_orig'):
        r = I[f, n]
        print(f"{f:14s} {n:15s} low {r['low_dice']:.3f} mid {r['mid_dice']:.3f} high {r['high_dice']:.3f}  area% "
              f"{r['low_median_area_pct']:.1f}/{r['mid_median_area_pct']:.1f}/{r['high_median_area_pct']:.1f}  rho {r['spearman']:+.2f} partial {r['partial']:+.2f}")
    sp = [I[f, n]['spearman'] for n in ORDER]; pa = [I[f, n]['partial'] for n in ORDER]
    summary[f'{f}_ranges'] = dict(spearman=[min(sp), max(sp)], partial=[min(pa), max(pa)])
    print(f, 'spearman %.2f to %.2f, partial %.2f to %.2f' % (min(sp), max(sp), min(pa), max(pa)))
json.dump(summary, open(EXTRA / 'summary_extra.json', 'w', encoding='utf-8'), indent=1, default=float)

def bold_best(vals, sg, dec):
    shown = sorted({sg * float(f'{v:.{dec}f}') for v in vals}, reverse=True)
    second = shown[1] if len(shown) > 1 else None
    out = []
    for v in vals:
        s = f'{v:.{dec}f}'
        out.append(r'\textbf{%s}' % s if sg * float(s) == shown[0] else r'\underline{%s}' % s if sg * float(s) == second else s)
    return out

L = [r'\begin{table}[ht]', r'\centering\small\setlength{\tabcolsep}{4pt}',
     r'\caption{Boundary accuracy on the five test sets.}\label{tab:s_boundary}',
     r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lcccc@{}}\toprule',
     r'Model & BF1 $\uparrow$ & Boundary IoU $\uparrow$ & HD95 (px) $\downarrow$ & ASSD (px) $\downarrow$ \\\midrule']
cols = {m: bold_best([B[n, m]['macro'] for n in ORDER], sg, dec) for m, (_, dec, sg) in MET.items()}
for i, n in enumerate(ORDER):
    cells = []
    for m in MET:
        c = cols[m][i]
        if n != OURS and T['all', m, n]['p_holm13'] < .05:
            c += '$^{*}$'
        cells.append(c)
    L.append((r'\midrule' + '\n' if n == OURS else '') + f'{NAME[n]} & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule\end{tabular}\end{adjustbox}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Macro mean over the sets, from the binary masks of Table~3. BF1: boundary '
      r'F1 score with a tolerance of 0.75\% of the image diagonal; Boundary IoU: intersection over union of the inner boundary '
      r'bands, 2\% of the diagonal wide; HD95: larger of the two directed 95th percentiles of the contour distances; ASSD: '
      r'average symmetric surface distance. HD95 and ASSD are in pixels at the size of the reference mask. Bold: best value in '
      r'each column; underlined: second best; $\uparrow$ and $\downarrow$: higher or lower is better. $^\dagger$ImageNet-pretrained encoder. $^{*}$Differs from PolypOrient with '
      r'Holm-adjusted $p<0.05$ (paired sign-flip test over images within sets, 13 comparisons per metric).}', r'\end{table}']
table(SUP / 'table_s_boundary.tex', L)

L = [r'\begin{table}[p]', r'\centering\scriptsize\setlength{\tabcolsep}{3pt}',
     r'\caption{Boundary accuracy per test set.}\label{tab:s_boundary_sets}',
     r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}llcccccc@{}}\toprule',
     r'Metric & Model & ' + ' & '.join(SHORT[s] for s in SETS) + r' & Macro \\\midrule']
for m, (lab, dec, sg) in MET.items():
    grid = [[B[n, m]['sets'][j][0] for n in ORDER] for j in range(5)] + [[B[n, m]['macro'] for n in ORDER]]
    shown = [bold_best(col, sg, dec) for col in grid]
    for i, n in enumerate(ORDER):
        L.append((lab + (r' $\uparrow$' if sg > 0 else r' $\downarrow$') if i == 0 else '') + f' & {NAME[n]} & ' +
                 ' & '.join(shown[j][i] for j in range(6)) + r' \\')
    L.append(r'\midrule' if m != 'ASSD' else r'\bottomrule')
L += [r'\end{tabular}\end{adjustbox}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Mean over the images of each set; metrics as in Table~\ref{tab:s_boundary}. Bold: best value '
      r'in each column of each block; underlined: second best.}',
      r'\end{table}']
table(SUP / 'table_s_boundary_sets.tex', L)

L = [r'\begin{table}[t]', r'\centering\small\setlength{\tabcolsep}{3.5pt}',
     r'\caption{Three rules for turning the probability map into a mask.}\label{tab:s_maskrule}',
     r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lccccccccc@{}}\toprule',
     r' & & \multicolumn{2}{c}{Val} & \multicolumn{3}{c}{Test macro Dice} & \multicolumn{2}{c}{Empty} \\'
     r'\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}',
     r'Model & $\theta$ & at $\theta$ & at 0.5 & Min--max & Fixed & Validated & Fixed & Validated \\\midrule']
for n in ORDER:
    r = M[n]
    L.append((r'\midrule' + '\n' if n == OURS else '') + f"{NAME[n]} & {r['tau']:.2f} & {r['val_at_tau']:.3f} & {r['val_at_05']:.3f} & "
             f"{r['macro_mm']:.3f} & {r['macro_fx']:.3f} & {r['macro_va']:.3f} & {r['empty_fx']} & {r['empty_va']} \\\\")
L += [r'\bottomrule\end{tabular}\end{adjustbox}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Min--max: per-image normalization to 0--1, then threshold 0.5, the rule '
      r'of every other table; Fixed: sigmoid output above 0.5; Validated: sigmoid output above $\theta$, the threshold with the '
      r'highest mean Dice on the 145 validation images (grid 0.01 to 0.99), chosen per network without any test image. Val: '
      r'validation Dice at $\theta$ and at 0.5. Test macro Dice: on the 798 test images. Empty: test images, all with a polyp, '
      r'for which the rule leaves no foreground (none under min--max). $^\dagger$ImageNet-pretrained encoder.}', r'\end{table}']
table(SUP / 'table_s_maskrule.tex', L)

c0, c1 = cut['polyp_contrast'], cut['specular']
miss = summary['image_missing_contrast']
MISSING = '' if not miss else ('One ' + SHORT[miss[0][0]] + ' frame has' if len(miss) == 1 else f'{len(miss)} frames have') + \
    ' no computable contrast (the polyp or the ring around it has fewer than ten usable pixels) and ' + \
    ('is' if len(miss) == 1 else 'are') + ' left out of both analyses.'
L = [r'\begin{table}[t]', r'\centering\small\setlength{\tabcolsep}{3pt}',
     r'\caption{Dice by polyp contrast and by specular highlights.}\label{tab:s_image}',
     r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lcccccccccc@{}}\toprule',
     r' & \multicolumn{5}{c}{Polyp contrast} & \multicolumn{5}{c}{Specular highlights} \\\cmidrule(lr){2-6}\cmidrule(lr){7-11}',
     r'Model & Low & Mid & High & $\rho$ & Partial & Low & Mid & High & $\rho$ & Partial \\\midrule']
a0, a1 = I['polyp_contrast', OURS], I['specular', OURS]
L.append('Area (\\%) & ' + ' & '.join(f"{a0[f'{q}_median_area_pct']:.1f}" for q in ('low', 'mid', 'high')) + ' & & & ' +
         ' & '.join(f"{a1[f'{q}_median_area_pct']:.1f}" for q in ('low', 'mid', 'high')) + r' & & \\\midrule')
for n in ORDER:
    r0, r1 = I['polyp_contrast', n], I['specular', n]
    L.append((r'\midrule' + '\n' if n == OURS else '') + f'{NAME[n]} & ' +
             ' & '.join(f"{r0[f'{q}_dice']:.3f}" for q in ('low', 'mid', 'high')) + f" & {sgn(r0['spearman'], 2)} & {sgn(r0['partial'], 2)} & " +
             ' & '.join(f"{r1[f'{q}_dice']:.3f}" for q in ('low', 'mid', 'high')) + f" & {sgn(r1['spearman'], 2)} & {sgn(r1['partial'], 2)} \\\\")
L += [r'\bottomrule\end{tabular}\end{adjustbox}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Min--max rule. Contrast: CIELAB distance between the mean color of the '
      r'polyp and that of a ring around it; highlights: share of the field of view covered by small near-white spots; both on '
      r'the $352\times352$ frame. Tertiles are taken over the pooled test images (%d with a computable contrast; cut points '
      r'%.1f and %.1f for contrast, %.4f and %.4f for highlights). $\rho$: Spearman correlation with Dice; partial: rank '
      r'correlation adjusted for polyp area, test set and the other property. The row Area gives the median polyp area '
      r'(\%% of the frame) of each tertile. ' % (int(ok.sum()), c0[0], c0[1], c1[0], c1[1]) +
      r'$^\dagger$ImageNet-pretrained encoder. ' + MISSING + '}', r'\end{table}']
table(SUP / 'table_s_image.tex', L)
print('written', [f'table_s_{n}.tex' for n in ('boundary', 'boundary_sets', 'maskrule', 'image')])
