import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as st

st.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

OURS = 'polyporient'
BASELINES = ['unet', 'pranet', 'cmunext', 'edanet_orig', 'mkunet', 'tinyunet']
VARIANTS = ['polyporient_abl_no_rr', 'polyporient_abl_no_rr_wide', 'polyporient_abl_c4', 'polyporient_abl_no_aci',
            'polyporient_abl_no_fov', 'polyporient_abl_global_std']
LABELS = dict(st.NAMES, **{'pranet': 'PraNet$^\\dagger$', 'polyporient_abl_no_rr': 'w/o RR-Conv',
                           'polyporient_abl_no_rr_wide': 'w/o RR (wide)', 'polyporient_abl_c4': '4 orientations',
                           'polyporient_abl_no_aci': 'w/o ACI', 'polyporient_abl_no_fov': 'w/o FoV-Std',
                           'polyporient_abl_global_std': 'Global std', 'full': 'Full'})
SETS = list(st.SETS)

def read_scores(folder, names):
    dice = {}
    for n in names:
        with open(Path(folder) / f'{n}.csv', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                dice[n, r['dataset'], r['image']] = float(r['dice'])
    return dice

def select_models(dice, images):
    picks = {}
    for d in SETS:
        for img in images[d]:
            ours, base = dice[OURS, d, img], [dice[b, d, img] for b in BASELINES]
            if ours >= .85 and min(base) <= .75 and ours - min(base) >= .10:
                picks[d] = dict(image=img, rule='met'); break
        else:
            picks[d] = None
    return picks

def select_ablation(dice, images, used):
    picks = {}
    for d in SETS:
        cand = [img for img in images[d] if img != used.get(d) and dice[OURS, d, img] >= .85]
        margin = {img: min(dice[OURS, d, img] - dice[v, d, img] for v in VARIANTS) for img in cand}
        met = [img for img in cand if margin[img] >= .005]
        picks[d] = dict(image=met[0], rule='met') if met else \
            dict(image=max(cand, key=margin.get), rule=f'fallback: largest smallest margin {max(margin.values()):.4f}')
    return picks

def ellipses(pred, gt, most=2):
    err = pred ^ gt
    lab, n = ndimage.label(err, structure=np.ones((3, 3)))
    if n == 0:
        return []
    sizes = ndimage.sum(err, lab, range(1, n + 1))
    h, w = err.shape
    yy, xx = np.mgrid[:h, :w]
    out, floor = [], min(.01 * err.size, .5 * gt.sum()) if gt.any() else .01 * err.size
    for k in np.argsort(sizes)[::-1] + 1:
        if sizes[k - 1] < floor or len(out) == most:
            break
        ys, xs = np.nonzero(lab == k)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        ry = max((ys.max() - ys.min()) / 2 * 1.25, .07 * min(h, w))
        rx = max((xs.max() - xs.min()) / 2 * 1.25, .07 * min(h, w))
        inner = ((yy - cy) / (.75 * ry)) ** 2 + ((xx - cx) / (.75 * rx)) ** 2 <= 1
        if err[inner].mean() >= .15:
            out.append((cx, cy, rx, ry))
    return out

def masks_for(frames, names, ckpts, data):
    from fig_scores import build, predict, load_gt
    from utils.dataloader import TestDataset
    transform = TestDataset(str(data / 'TestDataset' / 'CVC-300' / 'images'), str(data / 'TestDataset' / 'CVC-300' / 'masks')).transform
    gts = {d: load_gt(data / 'TestDataset' / d / 'masks' / f['mask']) for d, f in frames.items()}
    out = {}
    for n in names:
        model = build(n, ckpts[n])
        for d, f in frames.items():
            out[n, d] = predict(model, transform, data / 'TestDataset' / d / 'images' / f['image'], gts[d].shape) > .5
    return gts, out

LEGEND = 'Number under each mask: Dice.  Red ellipses: largest regions where the prediction and GT disagree.'

def grid(frames, columns, gts, preds, dice, path, label_of, legend=LEGEND, title_size=7):
    rows = [d for d in SETS if d in frames]
    aspect = [gts[d].shape[0] / gts[d].shape[1] for d in rows]
    ncol = len(columns) + 2
    W, LEFT, GAP, TOP, TXT, FOOT = st.SUP_MM, 13.0, .8, 4.2, 3.6, 5.0
    cw = (W - LEFT) / ncol
    side = cw - GAP
    H = TOP + sum(side * a + TXT for a in aspect) + FOOT
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    y = H - TOP
    for i, d in enumerate(rows):
        f = frames[d]
        h = side * aspect[i]
        y -= h
        img = Image.open(Path(f['data']) / 'TestDataset' / d / 'images' / f['image']).convert('RGB')
        panels = [('Image', np.asarray(img), None), ('GT', gts[d], None)] + \
                 [(label_of(c), preds[c, d], dice.get((c, d, f['image']))) for c in columns]
        for j, (title, im, dsc) in enumerate(panels):
            ax = fig.add_axes([(LEFT + j * cw) / W, y / H, side / W, h / H])
            ax.imshow(im, cmap='gray', vmin=0, vmax=1, aspect='auto', interpolation='nearest' if j else 'antialiased')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ours = title in ('PolypOrient', 'Full')
                ax.set_title(title, fontsize=title_size, pad=2.5, color=st.OURS if ours else st.TEXT,
                             fontweight='bold' if ours else None)
            if j == 0:
                ax.set_ylabel(st.SETS[d], fontsize=7.5, rotation=0, ha='right', va='center', labelpad=3)
            if dsc is not None:
                ax.text(.5, -.04, f'{dsc:.3f}', transform=ax.transAxes, ha='center', va='top', fontsize=7, color=st.TEXT)
                for cx, cy, rx, ry in ellipses(im, gts[d]):
                    ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, fill=False, lw=.8, color=st.ERROR))
        y -= TXT
    fig.text(.5, 1.6 / H, legend, fontsize=6.5, ha='center', va='baseline', color='#444444')
    st.save_exact(fig, Path(f'{path}.pdf'), dpi=600)
    plt.close(fig)

def samples(frames_a, frames_b, data, path):
    W, LEFT, GAP, TOP = st.SUP_MM, 10.0, .8, 4.2
    cw = (W - LEFT) / 5
    side = cw - GAP
    h = side * 300 / 352
    H = TOP + 4 * (h + GAP)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    for j, d in enumerate(SETS):
        for k, frames in enumerate((frames_a, frames_b)):
            f = frames[d]
            img = Image.open(data / 'TestDataset' / d / 'images' / f['image']).convert('RGB')
            gt = Image.open(data / 'TestDataset' / d / 'masks' / f['mask']).convert('L')
            for r, im in ((2 * k, img), (2 * k + 1, gt)):
                ax = fig.add_axes([(LEFT + j * cw) / W, (H - TOP - (r + 1) * h - r * GAP) / H, side / W, h / H])
                ax.imshow(np.asarray(im.resize((352, 300))), cmap='gray', aspect='auto')
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if r == 0:
                    ax.set_title(st.SETS[d], fontsize=7.5, pad=2.5)
                if j == 0:
                    ax.set_ylabel('Image' if r % 2 == 0 else 'GT', fontsize=7.5, rotation=0, ha='right', va='center', labelpad=3)
    st.save_exact(fig, Path(f'{path}.pdf'), dpi=400)
    plt.close(fig)

def main():
    repo, data, scores, out, ckpt_dir, abl_dir = (Path(a) for a in sys.argv[1:7])
    only_models = len(sys.argv) > 7 and sys.argv[7] == 'models'
    sys.path.insert(0, str(repo)); sys.path.insert(0, str(Path(__file__).parent))
    import models
    models.list_models()
    import models.pranet as pranet
    res2net = pranet.res2net50_v1b_26w_4s
    pranet.res2net50_v1b_26w_4s = lambda pretrained=False, **k: res2net(pretrained=False, **k)
    from utils.dataloader import TestDataset
    out.mkdir(parents=True, exist_ok=True)
    images, maskname = {}, {}
    for d in SETS:
        t = TestDataset(str(data / 'TestDataset' / d / 'images'), str(data / 'TestDataset' / d / 'masks'))
        images[d] = [Path(p).name for p in t.images]
        maskname.update({(d, Path(p).name): Path(m).name for p, m in zip(t.images, t.gts)})
    dice = read_scores(scores, [OURS] + BASELINES + ([] if only_models else VARIANTS))
    ckpts = {n: ckpt_dir / f'{n}.pth' for n in [OURS] + BASELINES} | {v: abl_dir / f'{v}.pth' for v in VARIANTS}

    pick_m = select_models(dice, images)
    missing = [d for d, p in pick_m.items() if p is None]
    assert not missing, f'no frame meets the comparison rule in {missing}'
    for d, p in pick_m.items():
        p.update(mask=maskname[d, p['image']], data=str(data))
    gts, preds = masks_for(pick_m, [*BASELINES, OURS], ckpts, data)
    grid(pick_m, [*BASELINES, OURS], gts, preds, dice, out / 'fig_models', lambda c: LABELS[c],
         LEGEND + '  $^\\dagger$ImageNet-pretrained encoder.')
    if only_models:
        print('models', {st.SETS[d]: (p['image'], p['rule']) for d, p in pick_m.items()})
        print({(c, st.SETS[d]): round(dice[c, d, p['image']], 3) for d, p in pick_m.items() for c in [*BASELINES, OURS]})
        return
    pick_a = select_ablation(dice, images, {d: p['image'] for d, p in pick_m.items()})
    for picks in (pick_a,):
        for d, p in picks.items():
            p.update(mask=maskname[d, p['image']], data=str(data))

    gts_a, preds_a = masks_for(pick_a, [*VARIANTS, OURS], ckpts, data)
    grid(pick_a, [*VARIANTS, OURS], gts_a, preds_a, dice, out / 'fig_ablation', lambda c: LABELS['full' if c == OURS else c],
         title_size=6.5)
    samples(pick_m, pick_a, data, out / 'fig_samples')

    with open(out / 'figure_selection.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['figure', 'set', 'image', 'rule', 'model', 'dice', 'ellipses'])
        for fig_name, picks, cols, g_, p_ in (('models', pick_m, [*BASELINES, OURS], gts, preds),
                                             ('ablation', pick_a, [*VARIANTS, OURS], gts_a, preds_a)):
            for d, p in picks.items():
                for c in cols:
                    w.writerow([fig_name, d, p['image'], p['rule'], c, f"{dice[c, d, p['image']]:.4f}",
                                len(ellipses(p_[c, d], g_[d]))])
    for name, picks in (('models', pick_m), ('ablation', pick_a)):
        print(name, {st.SETS[d]: (p['image'], p['rule']) for d, p in picks.items()})

if __name__ == '__main__':
    main()
