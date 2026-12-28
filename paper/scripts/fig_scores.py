import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

TEST_SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')

def printed_table(notebook):
    cells = json.loads(Path(notebook).read_text(encoding='utf-8'))['cells']
    text = '\n'.join(''.join(o.get('text', '')) for c in cells if c['cell_type'] == 'code'
                     for o in c.get('outputs', []) if o.get('output_type') == 'stream').replace('\r', '\n')
    heads = re.findall(r'^\|\s+\|((?:\s*mDice\s*\|).*)\|\s*$', text, re.M)
    cols = [c.strip() for c in heads[-1].split('|')]
    test = {}
    for name, values in re.findall(r'^\|\s*(' + '|'.join(TEST_SETS) + r'|Mean)\s*\|(.+)\|\s*$', text, re.M):
        test[name] = dict(zip(cols, (float(v) for v in values.split('|'))))
    return test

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

@torch.no_grad()
def predict(model, transform, image, size):
    with open(image, 'rb') as f:
        x = transform(Image.open(f).convert('RGB')).unsqueeze(0)
    out = model(x)
    out = out[-1] if isinstance(out, (tuple, list)) else out
    p = torch.sigmoid(F.interpolate(out, size=size, mode='bilinear', align_corners=False)).squeeze().numpy()
    return (p - p.min()) / (p.max() - p.min() + 1e-8)

def load_gt(path):
    g = np.asarray(Image.open(path).convert('L'), np.float32)
    return (g / g.max() if g.max() > 0 else g) > .5

def main():
    repo, data, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    sys.path.insert(0, str(repo))
    import models
    models.list_models()
    import models.pranet as pranet
    res2net = pranet.res2net50_v1b_26w_4s
    pranet.res2net50_v1b_26w_4s = lambda pretrained=False, **k: res2net(pretrained=False, **k)
    from utils.dataloader import TestDataset
    from utils.metrics import dice_score
    out.mkdir(parents=True, exist_ok=True)
    pairs = {d: TestDataset(str(data / 'TestDataset' / d / 'images'), str(data / 'TestDataset' / d / 'masks')) for d in TEST_SETS}
    transform = pairs['CVC-300'].transform
    for spec in sys.argv[4:]:
        name, files = spec.split('=', 1)
        checkpoint, notebook = (files.split(',') + [None])[:2]
        target = out / f'{name}.csv'
        if target.exists():
            print('have', target.name); continue
        started, model, rows = time.time(), build(name, checkpoint), []
        for d, t in pairs.items():
            for image, mask in zip(t.images, t.gts):
                gt = load_gt(mask)
                rows.append(dict(dataset=d, image=Path(image).name, dice=dice_score(predict(model, transform, image, gt.shape), gt)))
        means = {d: np.mean([r['dice'] for r in rows if r['dataset'] == d]) for d in TEST_SETS}
        if notebook:
            table = printed_table(notebook)
            worst = max(abs(round(means[d], 4) - table[d]['mDice']) for d in TEST_SETS)
            assert worst <= .002, f'{name}: per-set Dice {means} differ from the printed table by {worst}'
        with open(str(target) + '.tmp', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, ['dataset', 'image', 'dice']); w.writeheader(); w.writerows(rows)
        Path(str(target) + '.tmp').replace(target)
        print(f'{name:28s} mean {np.mean(list(means.values())):.4f}  checked against notebook: {bool(notebook)}  '
              f'{time.time() - started:.0f} s', flush=True)

if __name__ == '__main__':
    main()
