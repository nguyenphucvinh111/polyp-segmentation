import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
DATA, SUP = ROOT / 'data' / 'polypgen', ROOT / 'supplementary' / 'tables'
OURS = 'polyporient'
NAME = {'unet': 'U-Net', 'pranet': 'PraNet$^\\dagger$', 'cmunext': 'CMUNeXt', 'fast_scnn': 'Fast-SCNN',
        'nanonet_orig': 'NanoNet-A', 'espnetv2_orig': 'ESPNetv2', 'enet_orig': 'ENet', 'edanet_orig': 'EDANet',
        'tinyunet': 'TinyU-Net', 'mkunet': 'MK-UNet', 'malunet': 'MALUNet', 'egeunet_orig': 'EGE-UNet', 'dhrnet': 'DHR-Net',
        OURS: 'PolypOrient'}
RULES = ('mm', 'fx', 'va')
COLS = ['model', 'group', 'image', 'height', 'width', 'gt_empty', 'G', 'p_max'] + [f'{c}_{k}' for k in RULES for c in 'PI']
SMOOTH = 1e-8

with open(ROOT / 'data' / 'measure' / 'complexity.csv', encoding='utf-8') as f:
    params = {r['model']: int(r['params']) for r in csv.DictReader(f)}
ORDER = sorted((n for n in NAME if n != OURS), key=params.get) + [OURS]
THETA = {n: json.loads((ROOT / 'data' / 'extra' / f'val_{n}.json').read_text(encoding='utf-8'))['tau'] for n in NAME}

if len(sys.argv) > 1:
    res = Path(sys.argv[1])
    meta = json.loads((res / 'meta.json').read_text(encoding='utf-8'))
    assert meta['frames'] == 1536, meta['frames']
    assert len(meta['theta']) == 13 and all(np.float32(meta['theta'][n]) == np.float32(THETA[n]) for n in meta['theta'])
    raw = pd.read_csv(res / 'per_frame.csv')
    assert set(raw.model) == set(meta['theta'])
    parts, later = [raw[COLS]], []
    for arg in sys.argv[2:]:
        run = Path(arg)
        env = json.loads((run / 'environment.json').read_text(encoding='utf-8'))
        summ = pd.read_csv(run / 'summary.csv')
        new = pd.read_csv(run / 'per_frame.csv')
        assert env['images'] == 1536 and set(new.model) == set(summ.model) == {r['model'] for r in env['runs']}
        assert not set(new.model) & set(pd.concat(parts).model), sorted(new.model.unique())
        assert all(np.float32(t) == np.float32(THETA[m]) for m, t in zip(summ.model, summ.theta)), 'theta'
        parts.append(new[COLS])
        later.append(dict(folder=run.name, gpu=env['gpu'], scoring_seconds=env['scoring_seconds'],
                          runs=env['runs']))
    pd.concat(parts, ignore_index=True).to_csv(DATA / 'maskrule_per_frame.csv', index=False, float_format='%.9g')
    (DATA / 'maskrule_meta.json').write_text(json.dumps({k: v for k, v in meta.items() if k != 'commit'}, indent=1), encoding='utf-8')
    (DATA / 'maskrule_meta_later.json').write_text(json.dumps(later, indent=1), encoding='utf-8')
meta = json.loads((DATA / 'maskrule_meta.json').read_text(encoding='utf-8'))
later = json.loads((DATA / 'maskrule_meta_later.json').read_text(encoding='utf-8'))
df = pd.read_csv(DATA / 'maskrule_per_frame.csv')
assert list(df.columns) == COLS and len(df) == 1536 * len(NAME) and set(df.model) == set(NAME)
assert df.groupby('model').size().eq(1536).all() and df.groupby('model').gt_empty.sum().eq(125).all()
assert (df.G[df.gt_empty == 1] == 0).all() and (df.G[df.gt_empty == 0] > 0).all()
for k in RULES:
    assert ((df[f'I_{k}'] <= df[f'P_{k}']) & (df[f'I_{k}'] <= df.G)).all(), k
    df[f'dice_{k}'] = (2 * df[f'I_{k}'] + SMOOTH) / (df[f'P_{k}'] + df.G + SMOOTH)
    df[f'area_{k}'] = df[f'P_{k}'] / (df.height * df.width)
assert (df.P_mm > 0).all(), 'min-max always predicts a region'

old = pd.read_csv(DATA / 'per_image_dice.csv')
old = old[old.model.isin(list(NAME))]
both = df.merge(old[['model', 'group', 'image', 'gt_empty', 'mDice', 'Specificity']], on=['model', 'group', 'image'],
                suffixes=('', '_t4'), validate='one_to_one')
assert len(both) == len(df) and (both.gt_empty == both.gt_empty_t4).all()
e = both.gt_empty == 1
check = dict(max_abs_dice_mm_vs_table4=float((both.dice_mm - both.mDice).abs().max()),
             max_abs_area_empty_vs_1_minus_specificity=float((both.area_mm[e] - (1 - both.Specificity[e])).abs().max()))
assert check['max_abs_dice_mm_vs_table4'] < 2e-5 and check['max_abs_area_empty_vs_1_minus_specificity'] < 1e-6, check
print('checks:', check)

pos, neg = df[df.gt_empty == 0], df[df.gt_empty == 1]
S = {}
for n in ORDER:
    p, q, a = pos[pos.model == n], neg[neg.model == n], df[df.model == n]
    r = dict(theta=THETA[n], p_max_median_empty=float(q.p_max.median()), p_max_median_polyp=float(p.p_max.median()))
    for k in RULES:
        r[f'empty_with_region_{k}'] = int((q[f'P_{k}'] > 0).sum())
        r[f'empty_area_mean_pct_{k}'] = float(100 * q[f'area_{k}'].mean())
        r[f'empty_area_median_pct_{k}'] = float(100 * q[f'area_{k}'].median())
        r[f'polyp_macro_dice_{k}'] = float(p.groupby('group')[f'dice_{k}'].mean().mean())
        r[f'polyp_pooled_dice_{k}'] = float(p[f'dice_{k}'].mean())
        r[f'polyp_no_foreground_{k}'] = int((p[f'P_{k}'] == 0).sum())
        r[f'polyp_dice_below_1e-6_{k}'] = int((p[f'dice_{k}'] < 1e-6).sum())
        r[f'polyp_dice_below_0.5_{k}'] = int((p[f'dice_{k}'] < .5).sum())
        r[f'all_macro_dice_{k}'] = float(a.groupby('group')[f'dice_{k}'].mean().mean())
    S[n] = r
change = {(n, k): S[n][f'polyp_macro_dice_{k}'] - S[n]['polyp_macro_dice_mm'] for n in ORDER for k in ('fx', 'va')}
area = {(n, k): S[n][f'empty_area_mean_pct_{k}'] - S[n]['empty_area_mean_pct_mm'] for n in ORDER for k in ('fx', 'va')}
rank = {k: sorted(ORDER, key=lambda n: -S[n][f'polyp_macro_dice_{k}']) for k in RULES}
big, wide = max(change, key=lambda x: abs(change[x])), max(area, key=lambda x: abs(area[x]))
out = dict(source='polypgen/polyporient_polypgen_thresholds_colab.ipynb', gpu=meta['gpu'],
           scoring_seconds=meta['scoring_seconds'],
           later_runs=[dict(source='polypgen/dhrnet_polypgen_colab.ipynb' if any(r['model'] == 'dhrnet' for r in x['runs']) else x['folder'],
                            **{k: x[k] for k in ('gpu', 'scoring_seconds')}, models=[r['model'] for r in x['runs']])
                       for x in later],
           checks=check, models=S,
           largest_macro_dice_change=dict(model=big[0], rule=big[1], value=change[big]),
           largest_mean_area_change_pct=dict(model=wide[0], rule=wide[1], value=area[wide]),
           empty_with_region_range={k: [min(S[n][f'empty_with_region_{k}'] for n in ORDER),
                                        max(S[n][f'empty_with_region_{k}'] for n in ORDER)] for k in ('fx', 'va')},
           polyp_rank={k: rank[k] for k in RULES})
(DATA / 'maskrule_summary.json').write_text(json.dumps(out, indent=1), encoding='utf-8')

L = [r'\begin{table}[ht]', r'\centering\small\setlength{\tabcolsep}{3pt}',
     r'\caption{The mask rules of Table~\ref{tab:s_maskrule} on the 1,536 PolypGen frames.}\label{tab:s_polypgen_maskrule}',
     r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lccccccccccc@{}}\toprule',
     r' & & \multicolumn{5}{c}{125 frames without a polyp} & \multicolumn{5}{c}{1,411 frames with a polyp} \\'
     r'\cmidrule(lr){3-7}\cmidrule(lr){8-12}',
     r' & & \multicolumn{2}{c}{With a region} & \multicolumn{3}{c}{Area, \% (median)} & \multicolumn{3}{c}{Macro Dice} & '
     r'\multicolumn{2}{c}{No foreground} \\\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}',
     r'Model & $\theta$ & Fixed & Validated & Min--max & Fixed & Validated & Min--max & Fixed & Validated & Fixed & Validated \\\midrule']
for n in ORDER:
    r = S[n]
    cells = [f"{r['theta']:.2f}", str(r['empty_with_region_fx']), str(r['empty_with_region_va'])]
    cells += [f"{r[f'empty_area_mean_pct_{k}']:.1f} ({r[f'empty_area_median_pct_{k}']:.1f})" for k in RULES]
    cells += [f"{r[f'polyp_macro_dice_{k}']:.3f}" for k in RULES]
    cells += [str(r['polyp_no_foreground_fx']), str(r['polyp_no_foreground_va'])]
    L.append((r'\midrule' + '\n' if n == OURS else '') + f'{NAME[n]} & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule\end{tabular}\end{adjustbox}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Same $\theta$ as in Table~\ref{tab:s_maskrule}, chosen on the 145 '
      r'validation images without any PolypGen frame. Without a polyp: the 125 frames with an empty reference mask; With a '
      r'region: frames on which the rule predicts at least one foreground pixel (all 125 under min--max); Area: predicted '
      r'foreground as a percentage of the frame, mean over these frames and, in parentheses, median. With a polyp: Macro Dice '
      r'is the mean over the six centers of the per-center Dice, as in Table~4; No foreground: frames left without any '
      r'predicted pixel (none under min--max). $^\dagger$ImageNet-pretrained encoder.}', r'\end{table}']
(SUP / 'table_s_polypgen_maskrule.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

o = S[OURS]
print('PolypOrient: empty frames with a region', [o[f'empty_with_region_{k}'] for k in RULES],
      '| mean area %', [round(o[f'empty_area_mean_pct_{k}'], 2) for k in RULES],
      '| median %', [round(o[f'empty_area_median_pct_{k}'], 2) for k in RULES],
      '| p_max median empty', round(o['p_max_median_empty'], 4))
print('PolypOrient: polyp macro Dice', [round(o[f'polyp_macro_dice_{k}'], 4) for k in RULES],
      '| no foreground', [o[f'polyp_no_foreground_{k}'] for k in RULES])
for n in ('pranet', 'unet', 'edanet_orig'):
    s = S[n]
    print(f'{n}: empty with region', [s[f'empty_with_region_{k}'] for k in RULES], 'mean %',
          [round(s[f'empty_area_mean_pct_{k}'], 2) for k in RULES], 'median %', [round(s[f'empty_area_median_pct_{k}'], 2) for k in RULES],
          '| macro', [round(s[f'polyp_macro_dice_{k}'], 4) for k in RULES], 'no fg', [s[f'polyp_no_foreground_{k}'] for k in RULES])
print('largest macro Dice change', out['largest_macro_dice_change'], '| largest mean area change', out['largest_mean_area_change_pct'])
print('empty frames with a region, range over networks', out['empty_with_region_range'])
print('rank unchanged vs min-max:', {k: rank[k] == rank['mm'] for k in ('fx', 'va')},
      '| top three', {k: rank[k][:3] for k in RULES})
print('written', DATA / 'maskrule_summary.json', SUP / 'table_s_polypgen_maskrule.tex')
