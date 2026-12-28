import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, TAB, SUP = ROOT / 'data', ROOT / 'tables', ROOT / 'supplementary' / 'tables'
TAB.mkdir(exist_ok=True); SUP.mkdir(parents=True, exist_ok=True)
SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')
SHORT = dict(zip(SETS, ('CVC-300', 'ClinicDB', 'ColonDB', 'ETIS', 'Kvasir')))
OURS = 'polyporient'
NAME = {'unet': 'U-Net', 'pranet': 'PraNet$^\\dagger$', 'cmunext': 'CMUNeXt', 'fast_scnn': 'Fast-SCNN',
        'nanonet_orig': 'NanoNet-A', 'espnetv2_orig': 'ESPNetv2', 'enet_orig': 'ENet', 'edanet_orig': 'EDANet',
        'tinyunet': 'TinyU-Net', 'mkunet': 'MK-UNet', 'malunet': 'MALUNet', 'egeunet_orig': 'EGE-UNet',
        'dhrnet': 'DHR-Net', 'edanet_eq': 'EDANet + ACI', OURS: 'PolypOrient'}
CITE = {'unet': 'unet', 'pranet': 'pranet', 'cmunext': 'cmunext', 'fast_scnn': 'fastscnn', 'nanonet_orig': 'nanonet',
        'espnetv2_orig': 'espnetv2', 'enet_orig': 'enet', 'edanet_orig': 'eda', 'tinyunet': 'tinyunet',
        'mkunet': 'mkunet', 'malunet': 'malunet', 'egeunet_orig': 'ege', 'dhrnet': 'dhrnet'}
BASELINES = list(CITE)
MINUS = '$-$'

def rd(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def f3(v):
    return f'{v:.3f}'

def sgn(v, d=4):
    s = f'{v:+.{d}f}'
    return (MINUS + s[1:]) if s[0] == '-' else s[1:] if s[0] == '+' else s

def ci(lo, hi, d=4):
    return f'({sgn(lo, d)}, {sgn(hi, d)})'

def pval(p):
    return f'{p:.4f}' if p < .01 else f'{p:.3f}'

def write(path, lines):
    text = '\n'.join(lines) + '\n'
    text = text.replace('\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}', '\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{@{}')
    text = text.replace('\\end{tabular*}', '\\end{tabular}\\end{adjustbox}')
    path.write_text(text, encoding='utf-8')
    print('wrote', path.relative_to(ROOT))

summary = json.load(open(DATA / 'stats' / 'summary.json'))
complexity = {r['model']: r for r in rd(DATA / 'measure' / 'complexity.csv')}
base = {r['registry']: r for r in rd(DATA / 'baseline_metrics_seed42.csv')}
comps = {r['model']: r for r in rd(DATA / 'stats' / 'comparisons.csv')}
order = sorted(BASELINES, key=lambda n: int(complexity[n]['params']))

cols = [*SETS, 'macro', 'strict']
val = {n: {**summary['per_set'][n], 'macro': summary['macro'][n], 'strict': summary['dedup'][n]['macro_strict']}
       for n in BASELINES + [OURS]}
def top2(values, dec=3, higher=True):
    shown = sorted({float(f'{v:.{dec}f}') for v in values}, reverse=higher)
    return shown[0], (shown[1] if len(shown) > 1 else None)

def mark(v, top, dec=3):
    s = f'{v:.{dec}f}'
    return f'\\textbf{{{s}}}' if float(s) == top[0] else f'\\underline{{{s}}}' if float(s) == top[1] else s

acc_top = {c: top2(val[n][c] for n in val) for c in cols}

def cell(n, c):
    star = '$^{*}$' if c == 'macro' and n != OURS and float(comps[n]['p_holm']) < .05 else ''
    return mark(val[n][c], acc_top[c]) + star

L = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{2.6pt}',
     r'\caption{Dice of the compared networks on the five test sets.}\label{tab:accuracy}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrccccccc@{}}\toprule',
     r'Model & Params (M) & MACs (G) & CVC-300 & ClinicDB & ColonDB & ETIS & Kvasir & Macro & Strict \\\midrule']
for n in order:
    p = int(complexity[n]['params']) / 1e6
    L.append(f"{NAME[n]}~\\cite{{{CITE[n]}}} & {p:.3f} & {float(complexity[n]['gmacs_thop']):.2f} & "
             + ' & '.join(cell(n, c) for c in cols) + r' \\')
L += [r'\midrule', f"PolypOrient (ours) & {int(complexity[OURS]['params']) / 1e6:.3f} & "
      f"{float(complexity[OURS]['gmacs_thop']):.2f} & " + ' & '.join(cell(OURS, c) for c in cols) + r' \\',
      r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Bold: best Dice in each column; underlined: second best. $^\dagger$ImageNet-pretrained encoder. $^{*}$Macro Dice differs from that of '
      r'PolypOrient with Holm-adjusted $p<0.05$.}',
      r'\end{table}']
write(TAB / 'table_accuracy.tex', L)

st = {r['module']: r for r in rd(DATA / 'measure' / 'stages.csv')}
P = lambda *m: sum(int(st[k]['params']) for k in m)
G = lambda *m: sum(float(st[k]['gmacs']) for k in m)
rows = [('FoV-Std', 'per-image standardization inside the field of view', '$3$, $352^2$', P('input_norm'), G('input_norm')),
        ('Stem', 'RR-Conv lift $3\\times3$, max-pool; RR-Conv $3\\times3$, max-pool', '$6{\\times}8$, $88^2$',
         P('stem.0', 'stem.1'), G('stem.0', 'stem.1')),
        ('E1', '1 residual block', '$8{\\times}8$, $88^2$', P('encoder.0'), G('encoder.0')),
        ('E2', 'max-pool, 2 residual blocks', '$16{\\times}8$, $44^2$', P('encoder.1'), G('encoder.1')),
        ('E3', 'max-pool, 3 residual blocks', '$24{\\times}8$, $22^2$', P('encoder.2'), G('encoder.2')),
        ('E4', 'max-pool, 3 residual blocks', '$32{\\times}8$, $11^2$', P('encoder.3'), G('encoder.3')),
        ('D3', '$1\\times1$ RR-Conv, upsample, add E3, 1 block', '$24{\\times}8$, $22^2$', P('project.2', 'decoder.2'),
         G('project.2', 'decoder.2')),
        ('D2', '$1\\times1$ RR-Conv, upsample, add E2, 1 block', '$16{\\times}8$, $44^2$', P('project.1', 'decoder.1'),
         G('project.1', 'decoder.1')),
        ('D1', '$1\\times1$ RR-Conv, upsample, add E1, 1 block', '$8{\\times}8$, $88^2$', P('project.0', 'decoder.0'),
         G('project.0', 'decoder.0')),
        ('Head', 'sum over orientations, $1\\times1$ conv., $\\times10$, upsample $\\times4$', '$1$, $352^2$', P('heads.0'),
         G('heads.0')),
        ('Aux.\\ heads', 'same as Head on E4, D3, D2 (training only)', '$1$, $352^2$', P('heads.1', 'heads.2', 'heads.3'), None)]
total_p = sum(r[3] for r in rows)
total_g = sum(r[4] for r in rows if r[4] is not None)
assert total_p == int(complexity[OURS]['params']), (total_p, complexity[OURS]['params'])
L = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\caption{Configuration of PolypOrient for a $352\times352$ input.}\label{tab:config}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule',
     r'Stage & Operations & Output & Params & MACs (G) \\\midrule']
for name, ops, outp, p, g in rows:
    L.append(f'{name} & {ops} & {outp} & {p:,} & ' + (f'{g:.3f}' if g is not None else '--') + r' \\')
L += [r'\midrule', f'Total & & & {total_p:,} & {total_g:.3f} \\\\', r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Output: features $\times$ orientations, spatial size.}', r'\end{table}']
write(TAB / 'table_config.tex', L)

edge = {(r['model'], r['precision']): r for r in rd(DATA / 'edge' / 'edge_summary.csv')}
deployed = sorted({m for m, _ in edge if m != OURS}, key=lambda n: int(complexity[n]['params'])) + [OURS]
L = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{2.4pt}',
     r'\caption{Cost of the deployed networks on the Jetson Orin Nano.}\label{tab:edge}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}\toprule',
     r' & & & Engine & \multicolumn{2}{c}{Latency (ms)} & End-to-end & Power & Energy & Dice \\'
     r'\cmidrule(lr){5-6}',
     r'Model & Params (M) & MACs (G) & (MB) & FP16 & FP32 & FP16, ms (p99) & (W) & (mJ) & (FP16) \\\midrule']
ECOL = {('fp16', 'size_MB'): (2, False), ('fp16', 'latency_ms_median'): (2, False), ('fp32', 'latency_ms_median'): (2, False),
        ('fp16', 'e2e_ms_mean'): (2, False), ('fp16', 'power_W'): (2, False), ('fp16', 'energy_mJ'): (1, False),
        ('fp16', 'dice_device'): (3, True)}
etop = {pk: top2((float(edge[n, pk[0]][pk[1]]) for n in deployed), d, hi) for pk, (d, hi) in ECOL.items()}

def ecell(n, prec, key):
    return mark(float(edge[n, prec][key]), etop[prec, key], ECOL[prec, key][0])

for n in deployed:
    a = edge[n, 'fp16']
    row = (f"{NAME[n]} & {int(complexity[n]['params']) / 1e6:.3f} & {float(complexity[n]['gmacs_thop']):.2f} & "
           f"{ecell(n, 'fp16', 'size_MB')} & {ecell(n, 'fp16', 'latency_ms_median')} & {ecell(n, 'fp32', 'latency_ms_median')} & "
           f"{ecell(n, 'fp16', 'e2e_ms_mean')} ({float(a['e2e_ms_p99']):.1f}) & {ecell(n, 'fp16', 'power_W')} & "
           f"{ecell(n, 'fp16', 'energy_mJ')} & {ecell(n, 'fp16', 'dice_device')} \\\\")
    if n == OURS:
        L.append(r'\midrule')
    L.append(row)
L += [r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Bold: best device measurement in each column; underlined: second best; '
      r'lower is better except for Dice.}', r'\end{table}']
write(TAB / 'table_edge.tex', L)

abl = {r['variant']: r for r in rd(DATA / 'ablation_report' / 'summary.csv')}
LAB = [('full', 'PolypOrient (full)', ''), ('no_rr', 'w/o RR-Conv', 'a'), ('no_aci', 'w/o ACI', 'b'),
       ('no_fov', 'w/o FoV-Std', 'c'), ('c4', '4 orientations', 'd'), ('global_std', 'Std.\\ over all pixels', 'e'),
       ('no_rr_wide', 'Independent, same width', 'f')]
L = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\caption{Ablation of PolypOrient.}\label{tab:ablation}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrcclc@{}}\toprule',
     r'Variant & Params (M) & MACs (G) & Val & Macro & $\Delta$ macro (95\% CI) & $p_\mathrm{Holm}$ \\\midrule']
for key, label, note in LAB:
    r = abl[key]
    lab = label + (f'\\textsuperscript{{{note}}}' if note else '')
    tail = (f"{sgn(float(r['dImage']))} {ci(float(r['CI low']), float(r['CI high']))} & {pval(float(r['p Holm']))}"
            if key != 'full' else '-- & --')
    L.append(f"{lab} & {int(r['params']) / 1e6:.3f} & {float(r['gmacs']):.2f} & {float(r['Val']):.3f} & "
             f"{summary['macro'][OURS if key == 'full' else 'polyporient_abl_' + key]:.3f} & {tail} \\\\")
    if key in ('full', 'no_fov'):
        L.append(r'\addlinespace[2pt]')
eq = summary['edanet_eq_vs_edanet']
L += [r'\midrule',
      f"EDANet & {int(complexity['edanet_orig']['params']) / 1e6:.3f} & {float(complexity['edanet_orig']['gmacs_thop']):.2f} & "
      f"{float(base['edanet_orig']['val_mDice']):.3f} & {summary['macro']['edanet_orig']:.3f} & -- & -- \\\\",
      f"EDANet + ACI & {int(complexity['edanet_eq']['params']) / 1e6:.3f} & {float(complexity['edanet_eq']['gmacs_thop']):.2f} & "
      f"{float(base['edanet_eq']['val_mDice']):.3f} & {summary['macro']['edanet_eq']:.3f} & "
      f"{sgn(eq['diff'])} {ci(eq['low'], eq['high'])} & {eq['p']:.3f}\\textsuperscript{{g}} \\\\",
      r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize '
      r'\textsuperscript{a}Independent $3\times3$ kernels; widths divided by $\sqrt{8}$ to keep the parameter count. '
      r'\textsuperscript{b}PyTorch default initialization and output gain 1, so two settings change at once. '
      r'\textsuperscript{c}No input standardization. '
      r'\textsuperscript{d}Ring rotation in $90^\circ$ steps only; widths divided by $\sqrt{2}$. '
      r'\textsuperscript{e}Per-image standardization over every pixel, black border included. '
      r'\textsuperscript{f}Independent kernels at the widths of the full model, i.e.\ similar MACs and eight times the parameters. '
      r'\textsuperscript{g}EDANet + ACI minus EDANet; a single comparison, $p$ not adjusted.}',
      r'\end{table}']
write(TAB / 'table_ablation.tex', L)

PG = DATA / 'polypgen'
CENT = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
PGNAME = {'PraNet': 'pranet', 'U-Net': 'unet', 'CMUNeXt': 'cmunext', 'EDANet': 'edanet_orig', 'ENet': 'enet_orig',
          'MK-UNet': 'mkunet', 'TinyU-Net': 'tinyunet', 'ESPNetv2': 'espnetv2_orig', 'Fast-SCNN': 'fast_scnn',
          'NanoNet-A': 'nanonet_orig', 'MALUNet': 'malunet', 'EGE-UNet': 'egeunet_orig', 'DHR-Net': 'dhrnet'}

def pg_runs(path, metric='mDice'):
    out = {}
    for r in rd(path):
        if r['metric'] == metric:
            out.setdefault(r['model'], {})[int(r['seed'])] = {k: float(r[k]) for k in CENT + ['Mean', 'All']}
    return out

L = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{2.6pt}',
     r'\caption{Zero-shot Dice on the six PolypGen centers.}\label{tab:polypgen}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccccc@{}}\toprule',
     r'Model & C1 & C2 & C3 & C4 & C5 & C6 & Macro & Pooled & Macro, all \\\midrule']
if (PG / 'polypgen_by_run_positive.csv').is_file() and (PG / 'polypgen_by_run.csv').is_file():
    pos, allf = pg_runs(PG / 'polypgen_by_run_positive.csv'), pg_runs(PG / 'polypgen_by_run.csv')
    pgs = json.load(open(PG / 'summary.json', encoding='utf-8'))
    tests = {PGNAME[r['baseline']]: r for r in rd(PG / 'polypgen_paired_tests.csv') if r['subset'] == 'positive frames'}
    pg_cols = CENT + ['Mean', 'All', 'all_Mean']

    def pg_val(n, seed=42):
        return {**pos[n][seed], 'all_Mean': allf[n][seed]['Mean']}

    pv = {n: pg_val(n) for n in BASELINES + [OURS]}
    ptop = {c: top2(pv[n][c] for n in pv) for c in pg_cols}

    def pg_cell(n, c):
        star = '$^{*}$' if c == 'Mean' and n != OURS and float(tests[n]['p_holm13']) < .05 else ''
        return mark(pv[n][c], ptop[c]) + star

    fr = pgs['frames']
    L.append('Polyp frames & ' + ' & '.join(f"{fr[c]['frames'] - fr[c]['empty']:,}" for c in CENT)
             + f" & & {pgs['total'] - pgs['empty_total']:,} &" + r' \\')
    L.append('All frames & ' + ' & '.join(f"{fr[c]['frames']:,}" for c in CENT)
             + f" & & & {pgs['total']:,}" + r' \\\midrule')
    for n in order:
        L.append(f'{NAME[n]} & ' + ' & '.join(pg_cell(n, c) for c in pg_cols) + r' \\')
    L += [r'\midrule', 'PolypOrient (ours) & ' + ' & '.join(pg_cell(OURS, c) for c in pg_cols) + r' \\']
else:
    for n in ['pranet', 'edanet_orig', 'mkunet', 'tinyunet', OURS]:
        if n == OURS:
            L.append(r'\midrule')
        L.append(f'{NAME[n]} & ' + ' & '.join([r'\pend{--}'] * 9) + r' \\')
L += [r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Bold: best Dice in each column; underlined: second best. C1--C6 and Macro: frames with a polyp; Pooled: mean over these '
      r'1,411 frames; Macro, all: macro mean over all 1,536 frames. $^\dagger$ImageNet-pretrained encoder. $^{*}$Macro '
      r'Dice differs from that of PolypOrient with Holm-adjusted $p<0.05$.}',
      r'\end{table}']
write(TAB / 'table_polypgen.tex', L)

M = ['mDice', 'mIoU', 'Recall', 'Precision', 'Specificity', 'HD95', 'wFb', 'Sm', 'Em', 'MAE']
L = [r'\begin{table}[ht]', r'\centering\scriptsize\setlength{\tabcolsep}{2.4pt}',
     r'\caption{Macro mean of the ten evaluation metrics on the five test sets.}\label{tab:s_metrics}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'c' * len(M) + r'@{}}\toprule',
     'Model & ' + ' & '.join(['Dice', 'IoU', 'Recall', 'Precision', 'Spec.', 'HD95', '$F^w_\\beta$', '$S_\\alpha$',
                              '$E_\\phi$', 'MAE']) + r' \\\midrule']
LOWER = {'HD95', 'MAE'}
MDEC = {m: 1 if m == 'HD95' else 3 for m in M}
mtop = {m: top2((float(base[n]['Mean_' + m]) for n in order + [OURS]), MDEC[m], m not in LOWER) for m in M}
for n in order + [OURS]:
    r = base[n]
    if n == OURS:
        L.append(r'\midrule')
    L.append(f'{NAME[n]} & ' + ' & '.join(mark(float(r['Mean_' + m]), mtop[m], MDEC[m]) for m in M) + r' \\')
L += [r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize The ten metrics are those printed by the evaluation code. HD95: in pixels '
      r'at the resolution of the reference mask; MAE: on the min--max normalized probability. Bold: best value in each column; '
      r'underlined: second best; lower is better for HD95 and MAE.}', r'\end{table}']
write(SUP / 'table_s_metrics.tex', L)

L = [r'\begin{table}[t]', r'\centering\scriptsize\setlength{\tabcolsep}{2.2pt}',
     r'\caption{Paired differences of Dice to PolypOrient on the five test sets.}\label{tab:s_pairs}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc c@{}}\toprule',
     'Model & ' + ' & '.join(SHORT[s] for s in SETS) + r' & Macro & $p_\mathrm{Holm}$ \\\midrule']
for n in order:
    r = comps[n]
    keys = [s_ + '_' for s_ in SETS] + ['']
    L.append(f'{NAME[n]} & ' + ' & '.join(sgn(float(r[k + 'diff']), 3) for k in keys) + f" & {pval(float(r['p_holm']))} \\\\")
    L.append(' & ' + ' & '.join('{\\tiny ' + ci(float(r[k + 'low']), float(r[k + 'high']), 3) + '}' for k in keys) + ' & \\\\[1pt]')
L += [r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Baseline minus PolypOrient, per test set and for the macro mean; second line '
      r'of each network: unadjusted 95\% bootstrap interval over images. $p_\mathrm{Holm}$: for the macro difference, Holm '
      r'adjustment over the 13 comparisons (smallest attainable value 0.0013).}', r'\end{table}']
write(SUP / 'table_s_pairs.tex', L)

dd = summary['dedup']
dt = {r['model']: r for r in rd(DATA / 'stats' / 'dedup_tests.csv')}
L = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\caption{Dice before and after removing near-duplicates.}\label{tab:s_dedup}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc l@{}}\toprule',
     r' & \multicolumn{2}{c}{ClinicDB} & \multicolumn{3}{c}{Macro} & \\\cmidrule(lr){2-3}\cmidrule(lr){4-6}',
     r'Model & All (62) & Filtered (28) & Original & Filtered & Strict & $\Delta$ strict (95\% CI) \\\midrule']
for n in order + [OURS]:
    r = dd[n]
    tail = f"{sgn(float(dt[n]['strict_diff']))} {ci(float(dt[n]['low']), float(dt[n]['high']))}" if n != OURS else '--'
    if n == OURS:
        L.append(r'\midrule')
    L.append(f"{NAME[n]} & {r['clinic_all']:.3f} & {r['clinic_filtered']:.3f} & {r['macro']:.3f} & "
             f"{r['macro_filtered']:.3f} & {r['macro_strict']:.3f} & {tail} \\\\")
L += [r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Filtered: without the 34 CVC-ClinicDB test frames that met the '
      r'near-duplicate criteria with a development image. Strict: without CVC-ClinicDB and the 60 CVC-ColonDB copies of '
      r'CVC-300 images, mean of the other four sets. $\Delta$ strict: paired difference to PolypOrient (baseline minus '
      r'PolypOrient) with its unadjusted 95\% interval, computed from unrounded per-image values and given to four decimals; '
      r'the main text rounds the same values to three decimals.}', r'\end{table}']
write(SUP / 'table_s_dedup.tex', L)

mo = {r['model']: r for r in rd(DATA / 'measure' / 'motion.csv')}
names_m = {**NAME, 'polyporient_abl_no_rr': 'PolypOrient w/o RR-Conv', 'polyporient_abl_no_aci': 'PolypOrient w/o ACI',
           'polyporient_abl_no_fov': 'PolypOrient w/o FoV-Std', 'polyporient_abl_c4': 'PolypOrient, 4 orientations',
           'polyporient_abl_global_std': 'PolypOrient, std.\\ over all pixels',
           'polyporient_abl_no_rr_wide': 'PolypOrient, independent, same width'}
L = [r'\begin{table}[ht]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\caption{Change of kernel direction during training.}\label{tab:s_motion}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrcccc@{}}\toprule',
     r'Network & Kernels & Epoch & Init.\ std & Predicted & Measured & Val Dice \\\midrule']
for n in sorted(mo, key=lambda k: float(mo[k]['cosine']), reverse=True):
    r = mo[n]
    L.append(f"{names_m.get(n, n)} & {r['layers']} & {r['epoch']} & {float(r['init_std']):.4f} & "
             f"{float(r['formula']):.3f} & {float(r['cosine']):.3f} & {float(r['val_dice']):.3f} \\\\")
L += [r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize Measured: cosine between each kernel after training (selected epoch) '
      r'and at its random start, averaged over kernels with at least 256 weights and weighted by their size. Predicted: '
      r'Eq.~(5) of the main text. Init.\ std: root-mean-square of the initial weights.}', r'\end{table}']
write(SUP / 'table_s_motion.tex', L)

L = [r'\begin{table}[ht]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\caption{Further measurements on the Jetson Orin Nano Super.}\label{tab:s_edge}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}\toprule',
     r'Model & Prec. & Weights (M) & Lat.\ p99 (ms) & FPS & E2E p99 (ms) & Peak mem.\ (MiB) & Idle (W) & '
     r'$|\Delta|$ max \\\midrule']
for n in deployed:
    for prec in ('fp16', 'fp32'):
        a = edge[n, prec]
        L.append(f"{NAME[n] if prec == 'fp16' else ''} & {prec.upper()} & {float(a['onnx_weights_M']):.3f} & "
                 f"{float(a['latency_ms_p99']):.2f} & {float(a['throughput_fps']):.1f} & {float(a['e2e_ms_p99']):.2f} & "
                 f"{a['peak_gpu_MiB']} & {float(a['idle_W']):.2f} & {float(a['max_abs_image_dice_change_vs_torch']):.4f} \\\\")
L += [r'\bottomrule\end{tabular*}',
      r'\par\smallskip\parbox{\linewidth}{\scriptsize TensorRT, batch 1. p99: 99th percentile. Peak memory: device memory of '
      r'the engine (weights and activation scratch). Weights: values stored in the exported graph; the ring-rotated kernels '
      r'of PolypOrient are unrolled into ordinary convolutions. FPS: throughput of back-to-back engine executions. '
      r'$|\Delta|$ max: largest change of a per-image Dice between the '
      r'engine and the PyTorch model on the 798 test images.}', r'\end{table}']
write(SUP / 'table_s_edge.tex', L)

vw = DATA / 'measure' / 'views.csv'
if vw.is_file():
    V = {r['model']: r for r in rd(vw)}
    keys = ['turn 90/180/270', 'flip (4)', 'turn 15/30/45', 'recolour (2)', 'black frame 24/48']
    L = [r'\begin{table}[ht]', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}',
         r'\caption{Agreement of predictions under transformations of the validation images.}\label{tab:s_views}',
         r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}\toprule',
         r'Network & Val Dice & $90^\circ$ turns & Flips & $15$--$45^\circ$ & Recolor & Black frame \\\midrule']
    for n, r in V.items():
        if r.get('check') != 'ok':
            continue
        L.append(f"{names_m.get(n, n)} & {float(r['val_dice']):.3f} & " +
                 ' & '.join(f"{float(r[k + ' agreement']):.3f}" for k in keys) + r' \\')
    L += [r'\bottomrule\end{tabular*}',
          r'\par\smallskip\parbox{\linewidth}{\scriptsize Dice between the prediction on a validation image and the prediction '
          r'on its transformed copy, mapped back; each value is the mean over the 145 validation images and over the '
          r'transformations of the group. Turns of $15^\circ$, $30^\circ$ and $45^\circ$ are scored inside the inscribed disc. '
          r'Recolor: channel gains $(0.9,0.8,0.75)$ and $(1.05,1.15,1.2)$. Black frame: a border of 24 or 48 pixels set to '
          r'black, scored inside the border.}', r'\end{table}']
    write(SUP / 'table_s_views.tex', L)
if (PG / 'polypgen_paired_tests.csv').is_file() and (PG / 'polypgen_by_run_positive.csv').is_file():
    tt = {(r['subset'], PGNAME[r['baseline']]): r for r in rd(PG / 'polypgen_paired_tests.csv')}

    def pg_pair(subset, n):
        r = tt[(subset, n)]
        return (f"{sgn(-float(r['delta_dice']), 3)} & {{\\tiny {ci(-float(r['ci_high']), -float(r['ci_low']), 3)}}} & "
                f"{pval(float(r['p_holm13']))} & {6 - int(r['centres_won'])}/6")

    L = [r'\begin{table}[ht]', r'\centering\scriptsize\setlength{\tabcolsep}{2.4pt}',
         r'\caption{Paired differences of Dice to PolypOrient on PolypGen.}\label{tab:s_polypgen_pairs}',
         r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{\hspace{10pt}}cccc@{}}\toprule',
         r' & \multicolumn{4}{c}{Frames with a polyp (1,411)} & \multicolumn{4}{c}{All frames (1,536)} \\'
         r'\cmidrule(lr){2-5}\cmidrule(l){6-9}',
         r'Model & $\Delta$ & 95\% interval & $p_\mathrm{Holm}$ & Higher & $\Delta$ & 95\% interval & $p_\mathrm{Holm}$ & Higher \\\midrule']
    for n in order:
        L.append(f'{NAME[n]} & ' + pg_pair('positive frames', n) + ' & ' + pg_pair('all frames', n) + r' \\')
    L += [r'\bottomrule\end{tabular*}',
          r'\par\smallskip\parbox{\linewidth}{\scriptsize Baseline minus PolypOrient, macro mean over the six centers, with '
          r'unadjusted 95\% bootstrap intervals in which frames are resampled within centers (10,000 rounds). '
          r'$p_\mathrm{Holm}$: two-sided sign-flip test, Holm-adjusted over the 13 published networks (smallest attainable '
          r'value 0.0013). Higher: number of centers on which the baseline had the higher mean Dice. Correlation between '
          r'frames of one patient may narrow the intervals and lower the $p$ values.}', r'\end{table}']
    write(SUP / 'table_s_polypgen_pairs.tex', L)

    L = [r'\begin{table}[ht]', r'\centering\scriptsize\setlength{\tabcolsep}{2.4pt}',
         r'\caption{Macro mean of the ten evaluation metrics on the six PolypGen centers.}\label{tab:s_polypgen_metrics}',
         r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'c' * len(M) + r'@{}}\toprule',
         'Model & ' + ' & '.join(['Dice', 'IoU', 'Recall', 'Precision', 'Spec.', 'HD95', '$F^w_\\beta$', '$S_\\alpha$',
                                  '$E_\\phi$', 'MAE']) + r' \\\midrule']
    pm = {m: pg_runs(PG / 'polypgen_by_run_positive.csv', m) for m in M}
    gtop = {m: top2((pm[m][n][42]['Mean'] for n in order + [OURS]), MDEC[m], m not in LOWER) for m in M}
    for n in order + [OURS]:
        if n == OURS:
            L.append(r'\midrule')
        L.append(f'{NAME[n]} & ' + ' & '.join(mark(pm[m][n][42]['Mean'], gtop[m], MDEC[m]) for m in M) + r' \\')
    L += [r'\bottomrule\end{tabular*}',
          r'\par\smallskip\parbox{\linewidth}{\scriptsize Zero-shot, on the 1,411 frames with a polyp; the ten metrics are those '
          r'printed by the evaluation code. HD95: in pixels at the resolution of the reference mask, which is larger for '
          r'PolypGen than for the benchmark sets; MAE: on the min--max normalized probability. Bold: best value in each column; '
          r'underlined: second best; lower is better for HD95 and MAE.}', r'\end{table}']
    write(SUP / 'table_s_polypgen_metrics.tex', L)
print('done')
