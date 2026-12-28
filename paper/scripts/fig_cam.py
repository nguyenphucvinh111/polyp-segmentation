import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as st

st.apply()
import matplotlib.pyplot as plt
from matplotlib import cm

LAYERS = [('E1', 'encoder', 0), ('E2', 'encoder', 1), ('E3', 'encoder', 2), ('E4', 'encoder', 3),
          ('D3', 'decoder', 2), ('D2', 'decoder', 1), ('D1', 'decoder', 0)]

def cams(model, x, size):
    acts = {}
    hooks = [getattr(model, group)[i].register_forward_hook(lambda m, inp, out, n=name: acts.__setitem__(n, out))
             for name, group, i in LAYERS]
    logits = model(x)
    for a in acts.values():
        a.retain_grad()
    p = torch.sigmoid(logits).detach()
    p = (p - p.min()) / (p.max() - p.min() + 1e-8)
    region = p > .5
    foreground = bool(region.any())
    target = logits[region].mean() if foreground else logits.max()
    model.zero_grad()
    target.backward()
    for h in hooks:
        h.remove()
    maps, flat = {}, {}
    for name, _, _ in LAYERS:
        a, g = acts[name], acts[name].grad
        w = g.mean((2, 3), keepdim=True)
        c = F.relu((w * a).sum(1, keepdim=True))
        c = F.interpolate(c, size=size, mode='bilinear', align_corners=False)[0, 0].detach()
        c = (c - c.min()) / (c.max() - c.min() + 1e-8)
        maps[name], flat[name] = c.numpy(), int(c.max().item() == 0)
    return maps, flat, 'predicted_foreground' if foreground else 'max_logit', logits.detach()

def overlay(image, cam_map):
    heat = cm.jet(np.rint(255 * cam_map).astype(np.uint8))[..., :3]
    return np.clip(.55 * np.asarray(image, np.float32) / 255. + .45 * heat, 0, 1)

def main():
    repo, data, checkpoint, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    name = sys.argv[5] if len(sys.argv) > 5 else 'fig_cam'
    sets = sys.argv[6:] or ['CVC-300', 'ETIS-LaribPolypDB']
    sys.path.insert(0, str(repo)); sys.path.insert(0, str(Path(__file__).parent))
    import models
    models.list_models()
    from utils.dataloader import TestDataset
    from fig_scores import build
    model = build('polyporient', checkpoint)
    for p in model.parameters():
        p.requires_grad_(True)
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for d in sets:
        t = TestDataset(str(data / 'TestDataset' / d / 'images'), str(data / 'TestDataset' / d / 'masks'))
        image_path, mask_path = t.images[0], t.gts[0]
        with open(image_path, 'rb') as f:
            image = Image.open(f).convert('RGB')
        x = t.transform(image).unsqueeze(0)
        maps, flat, target, logits = cams(model, x, (image.height, image.width))
        gt = np.asarray(Image.open(mask_path).convert('L'), np.float32)
        gt = (gt / gt.max() if gt.max() > 0 else gt) > .5
        prob = torch.sigmoid(F.interpolate(logits, size=gt.shape, mode='bilinear', align_corners=False)).squeeze().numpy()
        prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8)
        cases.append(dict(set=d, name=Path(image_path).name, image=image, gt=gt, pred=prob > .5, maps=maps, flat=flat, target=target))
    W, GAP = st.SUP_MM, .8
    if len(cases) <= 2:
        aspect = max(c['image'].size[1] / c['image'].size[0] for c in cases)
        cw = W / 5
        side = cw - GAP
        h = side * aspect
        NAME, TITLE, CASE_GAP, FOOT = 4.6, 3.6, 2.4, 7.0
        H = len(cases) * (NAME + 2 * (TITLE + h)) + (len(cases) - 1) * CASE_GAP + FOOT
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        y = H
        for c in cases:
            y -= NAME
            fig.text(.5, (y + 1.0) / H, f"{st.SETS[c['set']]} / {c['name']}", ha='center', va='bottom', fontsize=8)
            panels = [('Image', np.asarray(c['image'])), ('E1', None), ('E2', None), ('E3', None), ('E4', None),
                      ('GT', c['gt']), ('D3', None), ('D2', None), ('D1', None), ('Mask', c['pred'])]
            for r in range(2):
                y -= TITLE + h
                for k in range(5):
                    label, img = panels[5 * r + k]
                    ax = fig.add_axes([(k * cw + GAP / 2) / W, y / H, side / W, h / H])
                    ax.imshow(overlay(c['image'], c['maps'][label]) if img is None else img, cmap='gray', vmin=0, vmax=1, aspect='auto')
                    ax.set_xticks([]); ax.set_yticks([])
                    for s in ax.spines.values():
                        s.set_visible(False)
                    ax.set_title(label, fontsize=7.5, pad=2)
            y -= CASE_GAP
    else:
        cols = ['Image', 'E1', 'E2', 'E3', 'E4', 'D3', 'D2', 'D1', 'Mask', 'GT']
        LEFT, TOP, ROW_GAP, FOOT = 13.0, 4.2, 1.0, 7.0
        cw = (W - LEFT) / len(cols)
        side = cw - GAP
        hs = [side * c['image'].size[1] / c['image'].size[0] for c in cases]
        H = TOP + sum(hs) + ROW_GAP * (len(cases) - 1) + FOOT
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        y = H - TOP
        for r, c in enumerate(cases):
            y -= hs[r]
            for k, label in enumerate(cols):
                img = {'Image': np.asarray(c['image']), 'GT': c['gt'], 'Mask': c['pred']}.get(label)
                ax = fig.add_axes([(LEFT + k * cw) / W, y / H, side / W, hs[r] / H])
                ax.imshow(overlay(c['image'], c['maps'][label]) if img is None else img, cmap='gray', vmin=0, vmax=1, aspect='auto')
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if r == 0:
                    ax.set_title(label, fontsize=7, pad=2)
                if k == 0:
                    ax.set_ylabel(st.SETS[c['set']], fontsize=7.5, rotation=0, ha='right', va='center', labelpad=3)
            y -= ROW_GAP
    bar = fig.add_axes([0, 1.0 / H, 1, 4.0 / H]); bar.axis('off')
    cax = bar.inset_axes([.40, .2, .20, .6])
    cax.imshow(np.linspace(0, 1, 256)[None], cmap='jet', aspect='auto'); cax.set_xticks([]); cax.set_yticks([])
    bar.text(.39, .5, 'Low (0)', ha='right', va='center', fontsize=7, transform=bar.transAxes)
    bar.text(.61, .5, '(1) High', ha='left', va='center', fontsize=7, transform=bar.transAxes)
    st.save_exact(fig, out / f'{name}.pdf', dpi=600 if len(cases) > 2 else 400)
    plt.close(fig)
    panels_dir = out / f'{name}_panels'
    panels_dir.mkdir(exist_ok=True)
    rows = []
    for c in cases:
        stem = f"{st.SETS[c['set']]}_{Path(c['name']).stem}"
        Image.fromarray(np.asarray(c['image'])).save(panels_dir / f'{stem}_image.png')
        Image.fromarray((c['gt'] * 255).astype(np.uint8)).save(panels_dir / f'{stem}_gt.png')
        Image.fromarray((c['pred'] * 255).astype(np.uint8)).save(panels_dir / f'{stem}_mask.png')
        for layer, _, _ in LAYERS:
            Image.fromarray(np.rint(255 * overlay(c['image'], c['maps'][layer])).astype(np.uint8)).save(panels_dir / f'{stem}_{layer}_overlay.png')
            rows.append(dict(dataset=c['set'], filename=c['name'], layer=layer, target=c['target'], flat=c['flat'][layer]))
    import csv
    with open(out / f'{name}_targets.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, ['dataset', 'filename', 'layer', 'target', 'flat']); w.writeheader(); w.writerows(rows)
    print('frames:', [(c['set'], c['name'], c['target'], [k for k, v in c['flat'].items() if v]) for c in cases])

if __name__ == '__main__':
    main()
