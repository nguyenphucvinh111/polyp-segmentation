import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as nd

sys.stdout.reconfigure(encoding='utf-8')
TEST_SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')
GRID = np.round(np.arange(.01, 1., .01), 2).astype(np.float32)
CROSS = nd.generate_binary_structure(2, 1)

def boundary_scores(p, g, bf_tol=.0075, biou_ratio=.02):
    p, g = np.asarray(p, bool), np.asarray(g, bool)
    diag = float(np.hypot(*g.shape))
    if not p.any() or not g.any():
        same = not p.any() and not g.any()
        return dict(BF1=float(same), HD95=0. if same else diag, ASSD=0. if same else diag, BIoU=float(same), diag=diag)
    u = p | g
    r, c = np.flatnonzero(u.any(1)), np.flatnonzero(u.any(0))
    s = np.s_[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    p, g = np.pad(p[s], 1), np.pad(g[s], 1)
    cp, cg = p & ~nd.binary_erosion(p, CROSS), g & ~nd.binary_erosion(g, CROSS)
    a, b = nd.distance_transform_edt(~cg)[cp], nd.distance_transform_edt(~cp)[cg]
    t = bf_tol * diag
    pr, rc = (a <= t).mean(), (b <= t).mean()
    d = max(1, int(round(biou_ratio * diag)))
    bp, bg = (m & (nd.distance_transform_cdt(m, 'chessboard') <= d) for m in (p, g))
    return dict(BF1=float(2 * pr * rc / (pr + rc)) if pr + rc else 0.,
                HD95=float(max(np.percentile(a, 95), np.percentile(b, 95))),
                ASSD=float((a.sum() + b.sum()) / (len(a) + len(b))),
                BIoU=float((bp & bg).sum() / (bp | bg).sum()), diag=diag)

def describe(im, g):
    a = np.asarray(im, np.float32) / 255
    y = a @ np.array([.299, .587, .114], np.float32)
    lab, n = nd.label(nd.binary_opening(y > .08, iterations=2))
    fov = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:]) if n else np.ones_like(y, bool)
    fov = nd.binary_fill_holes(fov)
    w = a.min(2)
    bg = nd.grey_dilation(np.where(fov, nd.grey_erosion(np.where(fov, w, 1), size=(25, 25)), 0), size=(25, 25))
    sp = (w - bg >= .2) & (a.max(2) >= .75) & fov
    d = dict(rms_contrast=float(y[fov].std()), specular=float(sp.sum() / fov.sum()), polyp_contrast=np.nan)
    m = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((352, 352), Image.NEAREST)) > 127
    ring = nd.binary_dilation(m, iterations=12) & ~nd.binary_dilation(m, iterations=2) & fov & ~sp
    if (m & ~sp).sum() >= 10 and ring.sum() >= 10:
        lin = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
        xyz = lin @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]], np.float32) \
            / np.array([.9505, 1, 1.089], np.float32)
        f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
        L = np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
        d['polyp_contrast'] = float(np.linalg.norm(L[m & ~sp].mean(0) - L[ring].mean(0)))
    return d

def untie(model):
    for module in model.modules():
        for key, p in list(module._parameters.items()):
            if p is not None:
                module._parameters[key] = torch.nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad)
    return model

def build(name, checkpoint):
    from models import get_model
    model = untie(get_model(name))
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
    state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    now = model.state_dict()
    assert all(torch.equal(now[k], v) for k, v in state.items()), f'{checkpoint}: weights differ after loading'
    return model.eval()

def load_gt(path):
    g = np.asarray(Image.open(path).convert('L'), np.float32)
    return (g / g.max() if g.max() > 0 else g) > .5

@torch.no_grad()
def sigmoid_map(model, transform, image, size):
    with open(image, 'rb') as f:
        x = transform(Image.open(f).convert('RGB')).unsqueeze(0)
    out = model(x)
    out = out[-1] if isinstance(out, (tuple, list)) else out
    return torch.sigmoid(F.interpolate(out, size=size, mode='bilinear', align_corners=False)).squeeze().numpy()

def dice(b, g):
    return float((2 * (b & g).sum() + 1e-8) / (b.sum() + g.sum() + 1e-8))

def iou(b, g):
    return float(((b & g).sum() + 1e-8) / ((b | g).sum() + 1e-8))

def write_csv(path, rows):
    tmp = Path(str(path) + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def main():
    repo, data, paper = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    args = sys.argv[4:]
    out = paper / 'data' / 'extra'
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    from utils.dataloader import TestDataset, PolypDataset
    tests = {d: TestDataset(str(data / 'TestDataset' / d / 'images'), str(data / 'TestDataset' / d / 'masks')) for d in TEST_SETS}
    files = [(d, im, gt) for d, t in tests.items() for im, gt in zip(t.images, t.gts)]
    assert len(files) == 798, len(files)
    if args == ['--describe']:
        rows = []
        for d, im, gt in files:
            g = load_gt(gt).astype(np.float32)
            frame = Image.open(im).convert('RGB').resize((352, 352), Image.BILINEAR)
            rows.append(dict(dataset=d, image=Path(im).name, gt_frac=float(g.mean()), **describe(frame, g)))
        write_csv(out / 'descriptors.csv', rows)
        print('descriptors', len(rows), 'missing polyp contrast', sum(np.isnan(r['polyp_contrast']) for r in rows))
        return
    if args[:1] == ['--threads']:
        torch.set_num_threads(int(args[1])); args = args[2:]
    import models
    models.list_models()
    import models.pranet as pranet
    res2net = pranet.res2net50_v1b_26w_4s
    pranet.res2net50_v1b_26w_4s = lambda pretrained=False, **k: res2net(pretrained=False, **k)
    train = PolypDataset(str(data / 'TrainDataset' / 'images'), str(data / 'TrainDataset' / 'masks'), 352, is_train=False)
    order = np.random.default_rng(42).permutation(train.size).tolist()
    val = [(train.images[i], train.gts[i]) for i in order[:max(1, round(train.size * .1))]]
    assert train.size == 1450 and len(val) == 145, (train.size, len(val))
    transform = tests['CVC-300'].transform
    for spec in args:
        name, checkpoint = spec.split('=', 1)
        target = out / f'{name}.csv'
        if target.exists():
            print('have', target.name, flush=True); continue
        started, model = time.time(), build(name, checkpoint)
        curve = []
        for im, gt in val:
            g = load_gt(gt)
            p = sigmoid_map(model, transform, im, g.shape)
            s_all, s_g = np.sort(p.ravel()), np.sort(p[g])
            above = s_all.size - np.searchsorted(s_all, GRID, side='right')
            inter = s_g.size - np.searchsorted(s_g, GRID, side='right')
            curve.append((2 * inter + 1e-8) / (above + g.sum() + 1e-8))
        curve = np.mean(curve, 0)
        tau = float(GRID[int(np.argmax(curve))])
        near = GRID[curve >= curve.max() - .001]
        ref = {}
        with open(paper / 'data' / 'per_image_dice' / f'{name}.csv', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                ref[r['dataset'], r['image']] = float(r['dice'])
        rows, worst, gaps = [], 0., []
        for d, im, gt in files:
            g = load_gt(gt)
            p = sigmoid_map(model, transform, im, g.shape)
            q = (p - p.min()) / (p.max() - p.min() + 1e-8)
            rec = dict(model=name, dataset=d, image=Path(im).name, gt_frac=float(g.mean()), p_max=float(p.max()))
            for k, b in (('mm', q > .5), ('fx', p > np.float32(.5)), ('va', p > np.float32(tau))):
                rec[f'dice_{k}'] = dice(b, g)
                rec[f'area_{k}'] = float(b.mean())
            rec['iou_mm'] = iou(q > .5, g)
            rec.update(boundary_scores(q > .5, g))
            gaps.append(rec['dice_mm'] - ref[d, rec['image']]); worst = max(worst, abs(gaps[-1]))
            rows.append(rec)
        set_gap = max(abs(np.mean([x for x, (d, _, _) in zip(gaps, files) if d == s])) for s in TEST_SETS)
        assert worst < 1e-3 and set_gap < 1e-4, f'{name}: min-max Dice differs from data/per_image_dice ({worst}, {set_gap})'
        json.dump(dict(model=name, tau=tau, val_dice_at_tau=float(curve.max()), val_dice_at_05=float(curve[49]),
                       within_0001=[float(near[0]), float(near[-1])], grid=GRID.tolist(), curve=curve.tolist()),
                  open(out / f'val_{name}.json', 'w', encoding='utf-8'), indent=1)
        write_csv(target, rows)
        print(f'{name:16s} tau {tau:.2f} (val Dice {curve.max():.4f}, at 0.5 {curve[49]:.4f})  '
              f'test macro mm {np.mean([np.mean([r["dice_mm"] for r in rows if r["dataset"] == d]) for d in TEST_SETS]):.4f}  '
              f'max |dDice| {worst:.1e} (set means {set_gap:.1e})  {time.time() - started:.0f} s', flush=True)

if __name__ == '__main__':
    main()
