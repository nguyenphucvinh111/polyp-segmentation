import argparse
import csv
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODELS = ['polyporient', 'pranet', 'unet', 'cmunext', 'edanet_orig', 'enet_orig', 'mkunet', 'tinyunet',
          'espnetv2_orig', 'fast_scnn', 'nanonet_orig', 'malunet', 'egeunet_orig', 'dhrnet', 'edanet_eq']
METRICS = ['mDice', 'mIoU', 'Recall', 'Precision', 'Specificity', 'HD95', 'wFb', 'Sm', 'Em', 'MAE']
COUNTS = ['G', 'p_max', 'P_mm', 'I_mm', 'P_fx', 'I_fx', 'P_va', 'I_va']
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
CENTRES = [f'C{k}' for k in range(1, 7)]

def stem_key(path):
    return re.sub(r'[_-]?mask$', '', path.stem, flags=re.I).lower()

def list_frames(root):
    images, masks = {}, {}
    for path in sorted(root.rglob('*')):
        parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
        if path.suffix.lower() not in EXTENSIONS or path.name.startswith('.') or '__macosx' in parts:
            continue
        if any('seq' in p or 'negative' in p for p in parts):
            continue
        match = re.fullmatch(r'(images?|masks?)_c([1-6])', parts[-1] if parts else '')
        if not match:
            continue
        table = images if match[1].startswith('image') else masks
        key = (f'C{match[2]}', stem_key(path))
        if key in table:
            raise SystemExit(f'Two files for {key}: {table[key]} and {path}')
        table[key] = path
    return [(key[0], images[key], masks[key]) for key in sorted(images) if key in masks]

def load_mask(path):
    mask = np.asarray(Image.open(path).convert('L'), np.float32)
    if mask.max() == 0 or (path.suffix.lower() in ('.jpg', '.jpeg') and mask.max() < 30):
        return np.zeros(mask.shape, np.uint8)
    return (mask / mask.max() > 0.5).astype(np.uint8)

def difference_hash(path):
    pixels = np.asarray(Image.open(path).convert('L').resize((9, 8), Image.BILINEAR), np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).ravel()

def frame_table(polypgen, train_images):
    frames = list_frames(polypgen)
    if not frames:
        raise SystemExit(f'No PolypGen frames found under {polypgen}')
    development = np.stack([difference_hash(p) for p in sorted(Path(train_images).iterdir())])
    rows = []
    for group, image, mask in frames:
        gt = load_mask(mask)
        distance = (difference_hash(image)[None] != development).sum(1)
        rows.append(dict(group=group, image=image.name, mask=mask.name, height=gt.shape[0], width=gt.shape[1],
                         gt_empty=int(gt.sum() == 0), gt_frac=float(gt.mean()), near_dup=int(distance.min() <= 4),
                         hamming=int(distance.min()), path=str(image), mask_path=str(mask)))
    return rows

def score(probability, gt, theta):
    from utils.metrics import MetricCalculator
    normalized = (probability - probability.min()) / (probability.max() - probability.min() + 1e-8)
    calculator = MetricCalculator()
    calculator.update(normalized, gt)
    result = calculator.get_results()
    positive = gt > 0
    masks = dict(mm=normalized > 0.5, fx=probability > np.float32(0.5))
    if theta is not None:
        masks['va'] = probability > np.float32(theta)
    result.update(G=int(positive.sum()), p_max=float(probability.max()))
    for rule in ('mm', 'fx', 'va'):
        if rule in masks:
            result[f'P_{rule}'] = int(masks[rule].sum())
            result[f'I_{rule}'] = int((masks[rule] & positive).sum())
        else:
            result[f'P_{rule}'] = result[f'I_{rule}'] = ''
    return result

@torch.no_grad()
def probability_map(model, transform, path, size, device):
    with open(path, 'rb') as handle:
        x = transform(Image.open(handle).convert('RGB')).unsqueeze(0).to(device)
    out = model(x)
    out = out[-1] if isinstance(out, (tuple, list)) else out
    return torch.sigmoid(F.interpolate(out, size=size, mode='bilinear', align_corners=False)).squeeze().cpu().numpy()

def build(name, weights, device):
    import models
    from models import get_model
    from utils.checkpoint import Checkpointer, untie
    models.list_models()
    if name == 'pranet':
        import models.pranet as pranet
        backbone = pranet.res2net50_v1b_26w_4s
        pranet.res2net50_v1b_26w_4s = lambda pretrained=False, **kwargs: backbone(pretrained=False, **kwargs)
    model = untie(get_model(name))
    Checkpointer.load(model, str(weights), device=torch.device('cpu'))
    return model.to(device).eval()

def threshold(name, folder):
    path = Path(folder) / f'val_{name}.json'
    return json.loads(path.read_text(encoding='utf-8'))['tau'] if path.is_file() else None

def write_csv(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

def summary(rows):
    positive = [r for r in rows if r['gt_empty'] == 0]
    centres = [c for c in CENTRES if any(r['group'] == c for r in positive)]
    macro = np.mean([np.mean([r['mDice'] for r in positive if r['group'] == c]) for c in centres])
    pooled = np.mean([r['mDice'] for r in positive])
    macro_all = np.mean([np.mean([r['mDice'] for r in rows if r['group'] == c]) for c in centres])
    return macro, pooled, macro_all

def compare(name, rows, reference):
    scores = {}
    with open(reference / 'per_image_dice.csv', newline='', encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            if r['model'] == name:
                scores[r['group'], r['image']] = r
    if not scores:
        print(f'  {name}: not in {reference / "per_image_dice.csv"}')
        return
    counts = {}
    with open(reference / 'maskrule_per_frame.csv', newline='', encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            if r['model'] == name:
                counts[r['group'], r['image']] = r
    mine = {(r['group'], r['image']): r for r in rows}
    if set(mine) != set(scores):
        print(f'  {name}: {len(set(mine) ^ set(scores))} frames differ from the reference')
        return
    flags = sum(int(mine[k]['near_dup']) != int(scores[k]['near_dup']) or int(mine[k]['gt_empty']) != int(scores[k]['gt_empty'])
                for k in mine)
    gaps = {m: max(abs(float(mine[k][m]) - float(scores[k][m])) for k in mine) for m in METRICS}
    line = f'  {name}: {len(mine)} frames, flags differing {flags}, largest |difference| ' + \
           ', '.join(f'{m} {gaps[m]:.1e}' for m in METRICS)
    if counts:
        dice = lambda r, rule: (2 * float(r[f'I_{rule}']) + 1e-8) / (float(r[f'P_{rule}']) + float(r['G']) + 1e-8)
        rules = [rule for rule in ('mm', 'fx', 'va') if mine[next(iter(mine))][f'P_{rule}'] != '' and
                 counts[next(iter(counts))][f'P_{rule}'] != '']
        line += '; mask rules ' + ', '.join(f'{rule} {max(abs(dice(mine[k], rule) - dice(counts[k], rule)) for k in mine):.1e}'
                                            for rule in rules)
    print(line)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--polypgen', required=True, help='extracted PolypGen2021_MultiCenterData_v3 folder')
    parser.add_argument('--weights', default='weights', help='folder with <model>.pth')
    parser.add_argument('--train_images', default='data/TrainDataset/images', help='the 1,450 development images')
    parser.add_argument('--thresholds', default='paper/data/extra', help='folder with val_<model>.json')
    parser.add_argument('--out', default='results/polypgen')
    parser.add_argument('--models', nargs='+', default=MODELS)
    parser.add_argument('--reference', help='paper/data/polypgen, to compare every frame with the paper')
    parser.add_argument('--workers', type=int, default=4, help='processes that compute the metrics')
    args = parser.parse_args()

    from utils.dataloader import TestDataset
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = frame_table(Path(args.polypgen), args.train_images)
    write_csv(out / 'frames.csv', frames, ['group', 'image', 'mask', 'height', 'width', 'gt_empty', 'gt_frac',
                                           'near_dup', 'hamming'])
    print(f'{len(frames)} frames, {sum(r["gt_empty"] for r in frames)} empty masks, '
          f'{sum(r["near_dup"] for r in frames)} flagged as near-duplicates of development images')
    empty = out / '_empty'
    for sub in ('images', 'masks'):
        (empty / sub).mkdir(parents=True, exist_ok=True)
    transform = TestDataset(str(empty / 'images'), str(empty / 'masks')).transform
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.models:
            weights = Path(args.weights) / f'{name}.pth'
            if not weights.is_file():
                print(f'{name}: {weights} not found, skipped')
                continue
            model, theta = build(name, weights, device), threshold(name, args.thresholds)
            results, pending = [None] * len(frames), {}
            for index, frame in enumerate(frames):
                gt = load_mask(Path(frame['mask_path']))
                probability = probability_map(model, transform, frame['path'], gt.shape, device)
                pending[index] = pool.submit(score, probability, gt, theta)
                if len(pending) >= 2 * args.workers:
                    oldest = min(pending)
                    results[oldest] = pending.pop(oldest).result()
            for index, job in pending.items():
                results[index] = job.result()
            rows = [{**{k: frame[k] for k in ('group', 'image', 'mask', 'near_dup', 'gt_empty', 'gt_frac')}, **result}
                    for frame, result in zip(frames, results)]
            write_csv(out / f'{name}.csv', rows, ['group', 'image', 'mask', 'near_dup', 'gt_empty', 'gt_frac']
                      + METRICS + COUNTS)
            macro, pooled, macro_all = summary(rows)
            print(f'{name}: Dice macro {macro:.3f}, pooled {pooled:.3f} (frames with a polyp); '
                  f'macro over all frames {macro_all:.3f}')
            if args.reference:
                compare(name, rows, Path(args.reference))
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
