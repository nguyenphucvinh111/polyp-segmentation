"""Group-disjoint development split and test clusters.
Usage: python paper/scripts/group_split.py DATASET_ROOT [OUT_DIR]
DATASET_ROOT holds TrainDataset/ and TestDataset/. OUT_DIR defaults to paper/data/split_v2 and must contain
review_decisions.csv, the visual decision on every candidate pair."""
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

TEST_SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')
CLINICDB_SEQUENCE_ENDS = (25, 50, 67, 78, 103, 126, 151, 177, 199, 205, 227, 252, 277, 297, 317, 342, 363, 383,
                          408, 428, 447, 466, 478, 503, 528, 546, 571, 591, 612)
CANDIDATE = dict(hash=10, correlation=0.90, hash_only=4)
AUDIT = dict(hash=10, correlation=0.95)
FRAME_CORRELATION = 0.4
VALIDATION_SHARE = 0.1
SEED = 42
OLD_SPLIT = Path(__file__).resolve().parents[1] / 'data' / 'split' / 'development_split.csv'


def image_path(root, subset, name):
    return root / 'TrainDataset' / 'images' / name if subset == 'dev' else root / 'TestDataset' / subset / 'images' / name


def features(path):
    with Image.open(path) as im:
        rgb = im.convert('RGB')
    grey = rgb.convert('L')
    small = np.asarray(grey.resize((32, 32), Image.LANCZOS), np.float64)
    hashes = []
    for k in range(4):
        for view in (np.rot90(small, k), np.fliplr(np.rot90(small, k))):
            c = dctn(view, norm='ortho')[:8, :8].ravel()
            hashes.append(c > np.median(c[1:]))
    thumb = np.asarray(grey.resize((64, 64), Image.BOX), np.float32)
    return np.array(hashes), thumb, hashlib.sha256(rgb.tobytes()).hexdigest()


def normalise(a):
    a = a.reshape(len(a), -1).astype(np.float64)
    a -= a.mean(1, keepdims=True)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def best_pairs(hashes, thumbs):
    views = [normalise(np.stack([np.rot90(t, k) if f == 0 else np.fliplr(np.rot90(t, k)) for t in thumbs]))
             for k in range(4) for f in (0, 1)]
    n = len(thumbs)
    best_h = np.full((n, n), 65, np.int16)
    best_r = np.full((n, n), -2.0, np.float32)
    best_k = np.zeros((n, n), np.int8)
    for k in range(8):
        h = (hashes[:, 0][:, None, :] != hashes[None, :, k]).sum(2).astype(np.int16)
        r = (views[0] @ views[k].T).astype(np.float32)
        if k == 0:
            identity = (h <= AUDIT['hash']) & (r >= AUDIT['correlation'])
        better = (h < best_h) | ((h == best_h) & (r > best_r))
        best_h[better], best_r[better], best_k[better] = h[better], r[better], k
    return best_h, best_r, best_k, identity


class Groups:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def sequence(name):
    return int(np.searchsorted(CLINICDB_SEQUENCE_ENDS, int(Path(name).stem))) + 1


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv):
    sys.stdout.reconfigure(encoding='utf-8')
    if len(argv) < 2:
        raise SystemExit(__doc__)
    root = Path(argv[1])
    out = Path(argv[2]) if len(argv) > 2 else Path(__file__).resolve().parents[1] / 'data' / 'split_v2'
    items = [('dev', f) for f in sorted(os.listdir(root / 'TrainDataset' / 'images'))]
    items += [(s, f) for s in TEST_SETS for f in sorted(os.listdir(root / 'TestDataset' / s / 'images'))]
    subset = np.array([s for s, _ in items])
    name = np.array([f for _, f in items])
    clinic = np.array([Path(f).stem.isdigit() and s in ('dev', 'CVC-ClinicDB') for s, f in items])
    source = np.where(subset == 'dev', np.where(clinic, 'CVC-ClinicDB', 'Kvasir-SEG'), subset)
    seq = np.array([sequence(f) if c else 0 for (_, f), c in zip(items, clinic)])
    with ThreadPoolExecutor(8) as pool:
        feats = list(pool.map(lambda item: features(image_path(root, *item)), items))
    hashes = np.stack([f[0] for f in feats])
    thumbs = np.stack([f[1] for f in feats])
    pixels = np.array([f[2] for f in feats])
    best_h, best_r, best_k, audit = best_pairs(hashes, thumbs)
    n = len(items)
    iu, ju = np.triu_indices(n, 1)
    h, r = best_h[iu, ju], best_r[iu, ju]
    is_candidate = ((h <= CANDIDATE['hash']) & (r >= CANDIDATE['correlation'])) | (h <= CANDIDATE['hash_only'])
    buckets = {}
    for i, p in enumerate(pixels):
        buckets.setdefault(p, []).append(i)
    copies = {(a, b) for members in buckets.values() for x, a in enumerate(members) for b in members[x + 1:]}

    def needs_review(i, j):
        if clinic[i] and clinic[j] and seq[i] == seq[j]:
            return False
        if subset[i] != 'dev' and subset[j] != 'dev':
            return subset[i] != subset[j] and {subset[i], subset[j]} != {'CVC-300', 'CVC-ColonDB'}
        return True

    key = lambda i: f'{subset[i]}:{name[i]}'
    candidates = [(i, j) for i, j in zip(iu[is_candidate], ju[is_candidate]) if needs_review(i, j)]
    decisions = {}
    with open(out / 'review_decisions.csv', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            decisions[frozenset((row['image_a'], row['image_b']))] = row
    missing = [(key(i), key(j)) for i, j in candidates if frozenset((key(i), key(j))) not in decisions]
    if missing:
        raise SystemExit(f'{len(missing)} candidate pairs have no visual decision, e.g. {missing[:5]}')

    leak = Groups(n)
    for i in np.flatnonzero(clinic):
        first = np.flatnonzero(clinic & (seq == seq[i]))[0]
        leak.join(first, i)
    accepted = [(i, j) for i, j in candidates if decisions[frozenset((key(i), key(j)))]['decision'] == 'same scene']
    for i, j in accepted:
        leak.join(i, j)
    for i, j in copies:
        leak.join(i, j)

    roots = np.array([leak.find(i) for i in range(n)])
    has_dev = {g for g in set(roots) if (subset[roots == g] == 'dev').any()}
    dev = np.flatnonzero(subset == 'dev')
    group_name = {}
    for src, prefix in (('CVC-ClinicDB', 'C'), ('Kvasir-SEG', 'K')):
        members = sorted({roots[i] for i in dev if source[i] == src}, key=lambda g: min(name[roots == g]))
        for k, g in enumerate(members, 1):
            group_name[g] = f'{prefix}{seq[g]:02d}' if src == 'CVC-ClinicDB' else f'{prefix}{k:03d}'

    rng = np.random.default_rng(SEED)
    validation = set()
    for src in ('CVC-ClinicDB', 'Kvasir-SEG'):
        members = sorted({roots[i] for i in dev if source[i] == src}, key=lambda g: group_name[g])
        target = round(VALIDATION_SHARE * sum(source[dev] == src))
        count = 0
        for g in rng.permutation(len(members)):
            if count >= target:
                break
            validation.add(members[g])
            count += int(((roots == members[g]) & (subset == 'dev')).sum())
    dev_rows = [dict(image=name[i], source=source[i], group=group_name[roots[i]],
                     subset='validation' if roots[i] in validation else 'train') for i in dev]

    frames = Groups(n)
    for i in range(n):
        frames.join(i, roots[i])
    for s in ('CVC-ColonDB', 'ETIS-LaribPolypDB'):
        members = sorted(np.flatnonzero(subset == s), key=lambda i: int(Path(name[i]).stem))
        views = normalise(thumbs[members])
        for a, b in zip(range(len(members) - 1), range(1, len(members))):
            if views[a] @ views[b] >= FRAME_CORRELATION:
                frames.join(members[a], members[b])
    colondb_copies = {j if subset[j] == 'CVC-ColonDB' else i for i, j in copies
                      if {subset[i], subset[j]} == {'CVC-300', 'CVC-ColonDB'}}
    cluster_name = {}
    test_rows = []
    for s in TEST_SETS:
        members = sorted(np.flatnonzero(subset == s), key=lambda i: (len(name[i]), name[i]))
        for i in members:
            c = frames.find(i)
            cluster_name.setdefault((s, c), f'{s}-{len([k for k in cluster_name if k[0] == s]) + 1:03d}')
            if roots[i] in has_dev:
                reason = ('shares a CVC-ClinicDB sequence with development frames' if clinic[i]
                          else 'same scene as a development image')
            elif s == 'CVC-ColonDB' and i in colondb_copies:
                reason = 'pixel copy of a CVC-300 image'
            elif s == 'CVC-ClinicDB':
                reason = 'CVC-ClinicDB is left out of the strict view'
            else:
                reason = ''
            test_rows.append(dict(test_set=s, image=name[i], cluster=cluster_name[(s, c)],
                                  strict=int(reason == ''), reason=reason))

    pair_rows = []
    for i, j in candidates:
        d = decisions[frozenset((key(i), key(j)))]
        pair_rows.append(dict(image_a=key(i), image_b=key(j), sequence_a=seq[i] or '', sequence_b=seq[j] or '',
                              view=int(best_k[i, j]), hash_distance=int(best_h[i, j]),
                              correlation=round(float(best_r[i, j]), 4), decision=d['decision'], basis=d['basis']))

    old = {}
    with open(OLD_SPLIT, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            old[row['image']] = row['subset']
    index = {name[i]: i for i in dev}

    def overlap(assign):
        val = [index[k] for k, v in assign.items() if v == 'validation']
        train = np.array([index[k] for k, v in assign.items() if v == 'train'])
        tr = np.zeros(n, bool)
        tr[train] = True
        return dict(
            validation_images=len(val),
            meeting_audit_criteria_with_training=int(sum(audit[i, tr].any() or audit[tr, i].any() for i in val)),
            sharing_clinicdb_sequence_with_training=int(sum(clinic[i] and (tr & clinic & (seq == seq[i])).any() for i in val)),
            sharing_any_group_with_training=int(sum((tr & (roots == roots[i])).any() for i in val)))

    new = {row['image']: row['subset'] for row in dev_rows}
    out.mkdir(parents=True, exist_ok=True)
    for file, rows in (('development_split_v2.csv', dev_rows), ('test_split_v2.csv', test_rows),
                       ('candidate_pairs_v2.csv', pair_rows)):
        with open(out / file, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    count = lambda rows, **kw: sum(all(r[k] == v for k, v in kw.items()) for r in rows)
    sizes = np.bincount([sum(1 for r in dev_rows if r['group'] == g) for g in sorted(set(group_name.values()))])
    summary = dict(
        thresholds=dict(candidate=CANDIDATE, audit=AUDIT, consecutive_frame_correlation=FRAME_CORRELATION,
                        validation_share=VALIDATION_SHARE, seed=SEED),
        clinicdb_sequence_ends=CLINICDB_SEQUENCE_ENDS,
        candidate_pairs=len(candidates), accepted_pairs=len(accepted),
        development=dict(images=len(dev_rows), groups=len(group_name),
                         group_size_counts={int(k): int(v) for k, v in enumerate(sizes) if v},
                         **{f'{s}_{src}': count(dev_rows, subset=s, source=src)
                            for s in ('train', 'validation') for src in ('CVC-ClinicDB', 'Kvasir-SEG')},
                         validation_groups=sorted({r['group'] for r in dev_rows if r['subset'] == 'validation' and r['group'][0] == 'C'})),
        overlap_old_split=overlap(old), overlap_new_split=overlap(new),
        test={s: dict(images=count(test_rows, test_set=s), strict=count(test_rows, test_set=s, strict=1),
                      clusters=len({r['cluster'] for r in test_rows if r['test_set'] == s})) for s in TEST_SETS},
        sha256={f: sha256(out / f) for f in ('development_split_v2.csv', 'test_split_v2.csv',
                                             'candidate_pairs_v2.csv', 'review_decisions.csv')})
    (out / 'summary_v2.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('candidate_pairs', 'accepted_pairs', 'development', 'overlap_old_split',
                                              'overlap_new_split', 'test')}, indent=1))


if __name__ == '__main__':
    main(sys.argv)
