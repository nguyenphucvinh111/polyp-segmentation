import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.stdout.reconfigure(encoding='utf-8')

def minmax_mask(z):
    s = torch.sigmoid(z)
    return (s - s.min()) / (s.max() - s.min() + 1e-8) > .5

@torch.no_grad()
def turns(model, x):
    z = model(x)[0, 0]
    out = []
    for k in (1, 2, 3):
        zk = torch.rot90(model(torch.rot90(x, k, (2, 3)))[0, 0], -k, (0, 1))
        d = (zk - z).abs().max()
        out.append(dict(k=k, max_abs=float(d), rel=float(d / (z.max() - z.min())),
                        flip_fixed=float(((torch.sigmoid(zk) > .5) != (torch.sigmoid(z) > .5)).double().mean()),
                        flip_minmax=float((minmax_mask(zk) != minmax_mask(z)).double().mean())))
    return out

def summary(rows):
    keys = ('max_abs', 'rel', 'flip_fixed', 'flip_minmax')
    return {k: dict(max=max(r[k] for r in rows), mean=float(np.mean([r[k] for r in rows]))) for k in keys} | \
        dict(images=len(rows) // 3, changed_fixed=sum(r['flip_fixed'] > 0 for r in rows),
             changed_minmax=sum(r['flip_minmax'] > 0 for r in rows), comparisons=len(rows))

def main():
    repo, data, paper, checkpoint = (Path(a) for a in sys.argv[1:5])
    args = sys.argv[5:]
    n_double = 5
    if args[:1] == ['--double']:
        n_double, args = int(args[1]), args[2:]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from predict_extra import build
    from utils.dataloader import TestDataset, PolypDataset
    import models
    models.list_models()
    train = PolypDataset(str(data / 'TrainDataset' / 'images'), str(data / 'TrainDataset' / 'masks'), 352, is_train=False)
    order = np.random.default_rng(42).permutation(train.size).tolist()
    val = [train.images[i] for i in order[:max(1, round(train.size * .1))]]
    assert train.size == 1450 and len(val) == 145, (train.size, len(val))
    transform = TestDataset(str(data / 'TestDataset' / 'CVC-300' / 'images'),
                            str(data / 'TestDataset' / 'CVC-300' / 'masks')).transform

    def tensor(path):
        with open(path, 'rb') as f:
            return transform(Image.open(f).convert('RGB')).unsqueeze(0)

    result, started = dict(checkpoint=checkpoint.name, images=len(val)), time.time()
    model = build('polyporient', str(checkpoint))
    rows = [r | dict(image=Path(p).name) for p in val for r in turns(model, tensor(p))]
    result['float32'] = summary(rows)
    print('float32', json.dumps(result['float32']), f'{time.time() - started:.0f} s', flush=True)
    model64 = build('polyporient', str(checkpoint)).double()
    rows64 = [r for p in val[:n_double] for r in turns(model64, tensor(p).double())]
    result['float64'] = summary(rows64)
    print('float64', json.dumps(result['float64']), flush=True)

    with torch.no_grad():
        x = transform(Image.fromarray(np.zeros((500, 574, 3), np.uint8))).unsqueeze(0)
        inside = int((x.amax(1) > -1.6).sum())
        standardized = model.input_norm(x)
        z = model(x)[0, 0]
        result['black_frame'] = dict(
            size=[500, 574], pixels_above_tau=inside,
            input_range=[float(x.min()), float(x.max())],
            standardized_range=[float(standardized.min()), float(standardized.max())],
            finite=bool(torch.isfinite(z).all()), logit_range=[float(z.min()), float(z.max())],
            max_sigmoid=float(torch.sigmoid(z).max()),
            area_fixed=float((torch.sigmoid(z) > .5).double().mean()),
            area_minmax=float(minmax_mask(z).double().mean()))
    print('black', json.dumps(result['black_frame']), flush=True)

    result['references'] = {}
    for spec in args:
        name, ref = spec.split('=', 1)
        other = build(name, ref)
        result['references'][name] = summary([r for p in val for r in turns(other, tensor(p))])
        print(name, json.dumps(result['references'][name]), flush=True)
    out = paper / 'data' / 'extra' / 'equivariance.json'
    out.write_text(json.dumps(result, indent=1), encoding='utf-8')
    print('written', out, f'{time.time() - started:.0f} s')

if __name__ == '__main__':
    main()
