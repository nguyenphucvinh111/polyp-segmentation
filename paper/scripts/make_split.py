import csv
import os
import sys
from pathlib import Path

import numpy as np

EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

def pairs(root):
    img_dir, gt_dir = Path(root) / 'TrainDataset' / 'images', Path(root) / 'TrainDataset' / 'masks'
    images = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(EXTS))
    masks = {os.path.splitext(f)[0] for f in os.listdir(gt_dir) if f.lower().endswith(EXTS)}
    return [f for f in images if os.path.splitext(f)[0] in masks]

def main(argv):
    sys.stdout.reconfigure(encoding='utf-8')
    if len(argv) < 2:
        raise SystemExit(__doc__)
    out = Path(argv[2]) if len(argv) > 2 else Path(__file__).resolve().parents[1] / 'data' / 'split' / 'development_split.csv'
    names = pairs(argv[1])
    order = np.random.default_rng(42).permutation(len(names)).tolist()
    nval = max(1, round(len(names) * .1))
    validation = {names[i] for i in order[:nval]}
    rows = [{'image': n,
             'source': 'CVC-ClinicDB' if os.path.splitext(n)[0].isdigit() else 'Kvasir-SEG',
             'subset': 'validation' if n in validation else 'train'} for n in names]
    count = lambda key, value: sum(r[key] == value for r in rows)
    print(f"pairs {len(rows)} | train {count('subset', 'train')} | validation {count('subset', 'validation')} | "
          f"Kvasir-SEG {count('source', 'Kvasir-SEG')} | CVC-ClinicDB {count('source', 'CVC-ClinicDB')}")
    for src in ('Kvasir-SEG', 'CVC-ClinicDB'):
        print(f"  {src}: validation {sum(r['source'] == src and r['subset'] == 'validation' for r in rows)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['image', 'source', 'subset'])
        w.writeheader()
        w.writerows(rows)
    print('wrote', out)

if __name__ == '__main__':
    main(sys.argv)
