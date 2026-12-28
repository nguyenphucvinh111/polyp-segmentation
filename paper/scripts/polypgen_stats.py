import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
RES, PAPER = Path(sys.argv[1]), Path(sys.argv[2])
COMPACT = RES.is_file()
LATER = [] if COMPACT else [Path(a) for a in sys.argv[3:]]
OUT = Path(sys.argv[3]) if COMPACT else PAPER / 'data' / 'polypgen'
OUT.mkdir(parents=True, exist_ok=True)
OURS = 'polyporient'
CENTRES = [f'C{i}' for i in range(1, 7)]
MET = ['mDice', 'mIoU', 'Recall', 'Precision', 'Specificity', 'HD95', 'wFb', 'Sm', 'Em', 'MAE']

if COMPACT:
    df = pd.read_csv(RES)
    first = []
else:
    df = pd.concat([pd.read_csv(p) for p in sorted((RES / 'per_image').glob('*.csv'))], ignore_index=True)
    first = sorted(df.model.unique())
for folder in LATER:
    new = pd.concat([pd.read_csv(p) for p in sorted((folder / 'per_image').glob('*.csv'))], ignore_index=True)
    assert not set(new.model) & set(df.model), sorted(set(new.model) & set(df.model))
    ref = df[df.model == OURS].set_index('image')[['group', 'mask', 'near_dup', 'gt_empty', 'gt_frac']]
    for m, d in new.groupby('model'):
        d = d.set_index('image')
        assert len(d) == 1536 and d.index.is_unique and set(d.index) == set(ref.index), m
        assert (d[['group', 'mask', 'near_dup', 'gt_empty']] == ref.loc[d.index, ['group', 'mask', 'near_dup', 'gt_empty']]).all().all(), m
        assert np.allclose(d.gt_frac, ref.loc[d.index, 'gt_frac'], rtol=0, atol=1e-12), m
        print(f'{m}: same 1,536 frames, centers, masks and flags as the first run ({folder.name})')
    df = pd.concat([df, new], ignore_index=True)
df['name'] = df.image.map(lambda s: s.replace('\\', '/').rsplit('/', 1)[-1])
assert df.groupby('model').size().eq(1536).all(), df.groupby('model').size()
assert df.groupby('model').image.nunique().eq(1536).all()
models = sorted(df.model.unique())
print(len(models), 'models x', df.groupby('model').size().iloc[0], 'frames')

def table(d):
    per = d.groupby(['model', 'group'])[MET].mean()
    out = {}
    for m in models:
        p = per.loc[m].reindex(CENTRES)
        out[m] = {k: dict(**p[k].to_dict(), Mean=p[k].mean(), All=d[d.model == m][k].mean()) for k in MET}
    return out

pos = df[df.gt_empty == 0]
T_all, T_pos = table(df), table(pos)
by_run = {}
for name, T in (('polypgen_by_run.csv', T_all), ('polypgen_by_run_positive.csv', T_pos)):
    if COMPACT:
        by_run[name] = pd.DataFrame([dict(model=m, seed=42, metric=k, **{c: T[m][k][c] for c in CENTRES + ['Mean', 'All']})
                                     for m in models for k in MET])
        continue
    ref = pd.read_csv(RES / name)
    assert sorted(ref.model.unique()) == first
    worst = 0
    for _, r in ref.iterrows():
        for c in CENTRES + ['Mean', 'All']:
            worst = max(worst, abs(T[r.model][r.metric][c] - r[c]))
    print(f'{name}: largest difference to the notebook {worst:.2e}')
    assert worst < 1e-9
    later = [dict(model=m, seed=42, metric=k, **{c: T[m][k][c] for c in CENTRES + ['Mean', 'All']})
             for m in models if m not in first for k in MET]
    by_run[name] = pd.concat([ref, pd.DataFrame(later, columns=ref.columns)], ignore_index=True)

idx = df[df.model == OURS]
frames = {c: dict(frames=int((idx.group == c).sum()), empty=int(((idx.group == c) & (idx.gt_empty == 1)).sum()),
                  near_dup=int(((idx.group == c) & (idx.near_dup == 1)).sum()),
                  median_area_pct=float(100 * idx[(idx.group == c) & (idx.gt_empty == 0)].gt_frac.median()))
          for c in CENTRES}
print('frames', {c: (v['frames'], v['empty']) for c, v in frames.items()}, 'total', len(idx), int(idx.gt_empty.sum()))

empty = {}
for m in models:
    e = df[(df.model == m) & (df.gt_empty == 1)]
    area = 1 - e.Specificity
    empty[m] = dict(n=len(e), mean_dice=float(e.mDice.mean()), n_dice_one=int((e.mDice > .5).sum()),
                    mean_area_pct=float(100 * area.mean()), median_area_pct=float(100 * area.median()))
print('\nempty frames: mean Dice, frames scored 1, mean / median predicted area (% of frame)')
for m in sorted(models, key=lambda m: empty[m]['mean_area_pct']):
    v = empty[m]
    print(f"  {m:16s} {v['mean_dice']:.4f} {v['n_dice_one']:3d} {v['mean_area_pct']:6.2f} {v['median_area_pct']:6.2f}")

bench = json.loads((PAPER / 'data' / 'stats' / 'summary.json').read_text(encoding='utf-8'))['macro']
drop = {m: dict(benchmark=float(bench[m]), polypgen_pos=T_pos[m]['mDice']['Mean'], polypgen_all=T_all[m]['mDice']['Mean'],
                drop_pos=float(bench[m]) - T_pos[m]['mDice']['Mean']) for m in models if m in bench}
print('\nbenchmark macro -> PolypGen macro (frames with a polyp), drop')
for m in sorted(drop, key=lambda m: -drop[m]['drop_pos']):
    v = drop[m]
    print(f"  {m:16s} {v['benchmark']:.4f} -> {v['polypgen_pos']:.4f}  drop {v['drop_pos']:.4f}  ({100 * v['drop_pos'] / v['benchmark']:.1f}%)")

scratch = [m for m in models if m not in (OURS, 'pranet', 'edanet_eq')]
centre = {}
for c in CENTRES + ['Mean', 'All']:
    best = max(scratch, key=lambda m: T_pos[m]['mDice'][c])
    centre[c] = dict(ours=T_pos[OURS]['mDice'][c], pranet=T_pos['pranet']['mDice'][c], best_scratch=best,
                     best_scratch_dice=T_pos[best]['mDice'][c],
                     ours_all=T_all[OURS]['mDice'][c], pranet_all=T_all['pranet']['mDice'][c])
print('\nper centre (frames with a polyp): ours, PraNet, best scratch')
for c, v in centre.items():
    print(f"  {c:4s} {v['ours']:.4f} {v['pranet']:.4f} {v['best_scratch']} {v['best_scratch_dice']:.4f}")

fail = {m: dict(zero=int((pos[pos.model == m].mDice < 1e-6).sum()), below_half=int((pos[pos.model == m].mDice < .5).sum()))
        for m in models}
print('\nframes with a polyp (n = %d): Dice below 1e-6 / below 0.5' % (pos.model == OURS).sum())
for m in sorted(models, key=lambda m: fail[m]['below_half']):
    print(f"  {m:16s} {fail[m]['zero']:4d} {fail[m]['below_half']:4d}")

p0 = pos[pos.model == OURS].set_index('name')
edges = np.quantile(p0.gt_frac, [0, .2, .4, .6, .8, 1])
q = pd.cut(p0.gt_frac, edges, include_lowest=True, labels=False)
dice = pos.pivot_table(index='name', columns='model', values='mDice')
rng = np.random.default_rng(0)
size = {}
for k in range(5):
    names = q.index[q == k]
    row = {m: float(dice.loc[names, m].mean()) for m in models}
    boot = [dice.loc[rng.choice(names, len(names)), OURS].mean() for _ in range(10000)]
    row['ours_ci'] = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]
    row['n'], row['range_pct'] = int(len(names)), [float(100 * edges[k]), float(100 * edges[k + 1])]
    size[f'Q{k + 1}'] = row
print('\nsize quintiles (frames with a polyp): range %, n, ours [CI], PraNet, U-Net, EDANet, other scratch range')
for k, r in size.items():
    others = [r[m] for m in scratch]
    print(f"  {k} {r['range_pct'][0]:.2f}-{r['range_pct'][1]:.2f}% n={r['n']} ours {r[OURS]:.3f} [{r['ours_ci'][0]:.3f}, {r['ours_ci'][1]:.3f}]"
          f" PraNet {r['pranet']:.3f} U-Net {r['unet']:.3f} EDANet {r['edanet_orig']:.3f} scratch {min(others):.3f}-{max(others):.3f}"
          f" best scratch {max(scratch, key=lambda m: r[m])}")
small = {m: float(pos[(pos.model == m) & (pos.gt_frac < .02)].mDice.mean()) for m in models}
print(f"  below 2 percent (notebook rule): ours {small[OURS]:.4f} PraNet {small['pranet']:.4f} U-Net {small['unet']:.4f}")

clean = pos[pos.near_dup == 0]
mean_clean = {m: float(clean[clean.model == m].groupby('group').mDice.mean().reindex(CENTRES).mean()) for m in models}
order_a = sorted(models, key=lambda m: T_pos[m]['mDice']['Mean'])
order_b = sorted(models, key=lambda m: mean_clean[m])
swapped = sorted({tuple(sorted((a, b))) for i, a in enumerate(order_a) for b in order_a[i + 1:] if order_b.index(a) > order_b.index(b)})
print('\nwithout flagged frames (frames with a polyp): ranking', 'unchanged' if order_a == order_b else 'CHANGED',
      '| ours %.4f -> %.4f, PraNet %.4f -> %.4f' % (T_pos[OURS]['mDice']['Mean'], mean_clean[OURS],
                                                     T_pos['pranet']['mDice']['Mean'], mean_clean['pranet']),
      '| pairs that change order:', swapped)

print('\nprecision / recall / HD95 (macro, frames with a polyp)')
for m in ['pranet', OURS, 'unet', 'edanet_orig', 'mkunet']:
    print(f"  {m:16s} P {T_pos[m]['Precision']['Mean']:.4f} R {T_pos[m]['Recall']['Mean']:.4f} HD95 {T_pos[m]['HD95']['Mean']:.1f}")

def holm(p):
    order = np.argsort(p); out = np.empty(len(p)); run = 0
    for i, j in enumerate(order):
        run = max(run, min(1, (len(p) - i) * p[j])); out[j] = run
    return out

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

def differences(d, other):
    dice = d.groupby(['model', 'group', 'image']).mDice.mean()
    a, b = dice.loc[OURS], dice.loc[other]
    return {c: (a.loc[c] - b.loc[c].reindex(a.loc[c].index)).values for c in CENTRES}

NB_NAME = {'pranet': 'PraNet', 'unet': 'U-Net', 'cmunext': 'CMUNeXt', 'edanet_orig': 'EDANet', 'enet_orig': 'ENet',
           'mkunet': 'MK-UNet', 'tinyunet': 'TinyU-Net', 'espnetv2_orig': 'ESPNetv2', 'fast_scnn': 'Fast-SCNN',
           'nanonet_orig': 'NanoNet-A', 'malunet': 'MALUNet', 'egeunet_orig': 'EGE-UNet', 'edanet_eq': 'EDANet-eq (control)',
           'dhrnet': 'DHR-Net'}
nb = None if COMPACT else pd.read_csv(RES / 'polypgen_paired_tests.csv')
rows, worst = [], 0.0
for subset, d in (('all frames', df), ('positive frames', pos)):
    for m in [m for m in models if m != OURS]:
        diff, low, high, p = paired_tests(differences(d, m), rounds=10000, seed=0)
        won = int(sum(np.mean(v) > 0 for v in differences(d, m).values()))
        if m in first:
            ref = nb[(nb.subset == subset) & (nb.baseline == NB_NAME[m])]
            assert len(ref) == 1, (subset, m)
            ref = ref.iloc[0]
            worst = max(worst, *(abs(a - float(ref[k])) for a, k in ((diff, 'delta_dice'), (low, 'ci_low'), (high, 'ci_high'), (p, 'p'))))
            assert won == int(ref.centres_won), (subset, m)
            row = ref.drop(labels=['p_holm']).to_dict() | dict(source='notebook')
        else:
            row = dict(subset=subset, baseline=NB_NAME[m], seeds_ours=1, seeds_baseline=1, delta_dice=diff,
                       ci_low=low, ci_high=high, p=p, centres_won=won, source='polypgen_stats.py')
        rows.append(row)
print(f'\npaired tests recomputed for the {max(len(first) - 1, 0)} networks of the notebook: largest difference {worst:.1e}')
assert worst < 1e-12
tests = pd.DataFrame(rows)
tests = tests[tests.baseline != 'EDANet-eq (control)'].copy()
assert tests.groupby('subset').size().eq(13).all()
for s in tests.subset.unique():
    sel = tests.subset == s
    tests.loc[sel, 'p_holm13'] = holm(tests.loc[sel, 'p'].values)
print('paired tests (PolypOrient minus baseline, macro over centres)')
print(tests[['subset', 'baseline', 'delta_dice', 'ci_low', 'ci_high', 'p', 'p_holm13', 'centres_won', 'source']].round(4).to_string(index=False))

keep = ['model', 'seed', 'group', 'name', 'near_dup', 'gt_empty', 'gt_frac'] + MET
df[keep].rename(columns={'name': 'image'}).to_csv(OUT / 'per_image_dice.csv', index=False, float_format='%.6g')
for name, t in by_run.items():
    if COMPACT:
        t.to_csv(OUT / name, index=False)
        continue
    text = (RES / name).read_bytes().decode('utf-8')
    later = t[~t.model.isin(first)].to_csv(index=False, header=False, lineterminator='\n')
    with open(OUT / name, 'w', encoding='utf-8', newline='') as f:
        f.write(text + ('' if text.endswith('\n') else '\n') + later)
tests.to_csv(OUT / 'polypgen_paired_tests.csv', index=False)
summary = dict(frames=frames, total=int(len(idx)), empty_total=int(idx.gt_empty.sum()), near_dup_total=int(idx.near_dup.sum()),
               empty=empty, drop=drop, centre=centre, fail=fail, size=size, small_below_2pct=small,
               without_flagged=dict(ranking_unchanged=order_a == order_b, pairs_changing_order=swapped, mean=mean_clean),
               later_runs=[str(f.name) for f in LATER])
(OUT / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
print('\nwritten', OUT)
