import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

repo, scores, dedup, data, out = (Path(a) for a in sys.argv[1:6])
sys.path.insert(0, str(repo))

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

out.mkdir(parents=True, exist_ok=True)
SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')
OURS = 'polyporient'
BASELINES = ['unet', 'pranet', 'cmunext', 'fast_scnn', 'nanonet_orig', 'espnetv2_orig', 'enet_orig', 'edanet_orig',
             'tinyunet', 'mkunet', 'malunet', 'egeunet_orig', 'dhrnet']
LATE = ['dhrnet']
EXTRA = ['edanet_eq', 'polyporient_abl_no_rr', 'polyporient_abl_no_aci', 'polyporient_abl_no_fov', 'polyporient_abl_c4',
         'polyporient_abl_global_std', 'polyporient_abl_no_rr_wide']

def load(name):
    d = {}
    for r in csv.DictReader(open(scores / f'{name}.csv', encoding='utf-8')):
        d.setdefault(r['dataset'], {})[r['image']] = float(r['dice'])
    return d

S = {n: load(n) for n in [OURS] + BASELINES + EXTRA}
keys = {s: sorted(S[OURS][s]) for s in SETS}
for n, d in S.items():
    assert all(sorted(d[s]) == keys[s] for s in SETS), n

def macro(d, drop=None):
    drop = drop or {}
    return float(np.mean([np.mean([d[s][k] for k in keys[s] if k not in drop.get(s, ())]) for s in SETS
                          if len([k for k in keys[s] if k not in drop.get(s, ())])]))

def diffs(a, b, sets=SETS, drop=None):
    drop = drop or {}
    return {s: np.array([S[a][s][k] - S[b][s][k] for k in keys[s] if k not in drop.get(s, ())]) for s in sets}

summary = {'macro': {n: macro(d) for n, d in S.items()}}
summary['per_set'] = {n: {s: float(np.mean(list(d[s].values()))) for s in SETS} for n, d in S.items()}

rows = []
for b in BASELINES:
    obs, lo, hi, p = paired_tests(diffs(b, OURS))
    row = dict(model=b, macro=summary['macro'][b], diff=obs, low=lo, high=hi, p=p)
    for s in SETS:
        o2, l2, h2, p2 = paired_tests({s: diffs(b, OURS)[s]})
        row |= {f'{s}_diff': o2, f'{s}_low': l2, f'{s}_high': h2, f'{s}_p': p2}
    rows.append(row)
for r, q in zip(rows, holm([r['p'] for r in rows])):
    r['p_holm'] = float(q)
with open(out / 'comparisons.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
summary['comparisons'] = {r['model']: {k: r[k] for k in ('diff', 'low', 'high', 'p', 'p_holm')} for r in rows}
ctrl = paired_tests(diffs('edanet_eq', 'edanet_orig'))
summary['edanet_eq_vs_edanet'] = dict(zip(('diff', 'low', 'high', 'p'), ctrl))

pairs = [p for p in csv.DictReader(open(dedup / 'duplicate_pairs.csv', encoding='utf-8')) if p['confirmed'] == '1']
leak = {p['image_a'] for p in pairs if p['set_a'] == 'CVC-ClinicDB' and p['set_b'] in ('train', 'validation')}
root = data / 'TestDataset'
copies = set()
for p in pairs:
    if (p['set_a'], p['set_b']) == ('CVC-300', 'CVC-ColonDB') and float(p['correlation']) > .999:
        a = np.asarray(Image.open(root / 'CVC-300' / 'images' / p['image_a']).convert('RGB'))
        b = np.asarray(Image.open(root / 'CVC-ColonDB' / 'images' / p['image_b']).convert('RGB'))
        if a.shape == b.shape and np.array_equal(a, b):
            copies.add(p['image_b'])
summary['dedup_counts'] = dict(clinicdb_with_duplicate=len(leak), colondb_copies_of_cvc300=len(copies))
filtered = {'CVC-ClinicDB': leak}
strict_sets = [s for s in SETS if s != 'CVC-ClinicDB']
strict_drop = {'CVC-ColonDB': copies}

def strict(d):
    return float(np.mean([np.mean([d[s][k] for k in keys[s] if k not in strict_drop.get(s, ())]) for s in strict_sets]))

drows = []
for n in [OURS] + BASELINES + EXTRA:
    d = S[n]
    drows.append(dict(model=n, clinic_all=float(np.mean(list(d['CVC-ClinicDB'].values()))),
                      clinic_filtered=float(np.mean([v for k, v in d['CVC-ClinicDB'].items() if k not in leak])),
                      macro=macro(d), macro_filtered=macro(d, filtered), macro_strict=strict(d)))
with open(out / 'dedup.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, drows[0]); w.writeheader(); w.writerows(drows)
summary['dedup'] = {r['model']: r for r in drows}
trows = []
for b in BASELINES + ['edanet_eq']:
    obs, lo, hi, p = paired_tests(diffs(b, OURS, strict_sets, strict_drop))
    trows.append(dict(model=b, strict_diff=obs, low=lo, high=hi, p=p))
for r, q in zip(trows[:len(BASELINES)], holm([r['p'] for r in trows[:len(BASELINES)]])):
    r['p_holm'] = float(q)
with open(out / 'dedup_tests.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(trows[0]) + ['p_holm']); w.writeheader(); w.writerows(trows)
summary['dedup_tests'] = {r['model']: r for r in trows}

area = {}
for s in SETS:
    for k in keys[s]:
        g = np.asarray(Image.open(root / s / 'masks' / k).convert('L'), np.float32)
        g = g / g.max() > .5 if g.max() > 0 else g > 1
        area[s, k] = float(g.mean())
order = sorted(area, key=area.get)
edges = np.quantile([area[k] for k in order], [0, .2, .4, .6, .8, 1])
bins = np.clip(np.searchsorted(edges, [area[k] for k in order], side='right') - 1, 0, 4)
rng = np.random.default_rng(0)
srows = []
for n in [OURS] + [b for b in BASELINES if b not in LATE] + EXTRA + LATE:
    for q in range(5):
        members = [k for k, b in zip(order, bins) if b == q]
        v = np.array([S[n][s][k] for s, k in members])
        boot = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
        srows.append(dict(model=n, quintile=q + 1, low_edge=edges[q], high_edge=edges[q + 1], n=len(v),
                          mean=float(v.mean()), ci_low=float(np.percentile(boot, 2.5)),
                          ci_high=float(np.percentile(boot, 97.5))))
with open(out / 'sizes.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, srows[0]); w.writeheader(); w.writerows(srows)
with open(out / 'areas.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(('dataset', 'image', 'area_fraction'))
    w.writerows((s, k, area[s, k]) for s, k in order)
summary['size_edges'] = edges.tolist()
summary['size_n'] = [int((bins == q).sum()) for q in range(5)]
json.dump(summary, open(out / 'summary.json', 'w'), indent=1)
for r in rows:
    print(f"{r['model']:14s} macro {r['macro']:.4f}  diff {r['diff']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] "
          f"p {r['p']:.5f} holm {r['p_holm']:.5f}")
print('edanet_eq - edanet', summary['edanet_eq_vs_edanet'])
print(summary['dedup_counts'])
for r in drows:
    print(f"{r['model']:26s} clinic {r['clinic_all']:.4f} -> {r['clinic_filtered']:.4f} | macro {r['macro']:.4f} "
          f"filtered {r['macro_filtered']:.4f} strict {r['macro_strict']:.4f}")
for r in trows:
    print('strict', r)
print('size edges', np.round(edges, 4), summary['size_n'])
