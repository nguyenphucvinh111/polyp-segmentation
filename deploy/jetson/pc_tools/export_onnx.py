import argparse
import collections
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent

MODELS = {
    'polyporient': 'polyporient.pth',
    'pranet': 'pranet.pth',
    'unet': 'unet.pth',
    'edanet_orig': 'edanet_orig.pth',
    'enet_orig': 'enet_orig.pth',
    'espnetv2_orig': 'espnetv2_orig.pth',
    'nanonet_orig': 'nanonet_orig.pth',
    'egeunet_orig': 'egeunet_orig.pth',
    'malunet': 'malunet.pth',
    'mkunet': 'mkunet.pth',
    'tinyunet': 'tinyunet.pth',
    'cmunext': 'cmunext.pth',
    'fast_scnn': 'fast_scnn.pth',
}
RISKY_OPS = {'MaxUnpool', 'Unique', 'Loop', 'If', 'Scan', 'SequenceConstruct', 'SplitToSequence',
             'ConcatFromSequence', 'RandomNormal', 'RandomUniform', 'Multinomial', 'Col2Im', 'DFT', 'STFT',
             'StringNormalizer', 'Bernoulli'}
OPSET = 16

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

class Last(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out[-1] if isinstance(out, (tuple, list)) else out

def load(name, weights):
    from models import get_model
    model = get_model(name)
    checkpoint = torch.load(weights, map_location='cpu', weights_only=False)
    state = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
    state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    for module in model.modules():
        for key, p in list(module._parameters.items()):
            if p is not None:
                module._parameters[key] = nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad)
    model.load_state_dict(state, strict=True)
    now = model.state_dict()
    assert all(torch.equal(now[k], v) for k, v in state.items()), f'{weights}: loaded weights differ from the checkpoint'
    info = {k: checkpoint.get(k) for k in ('epoch', 'best_epoch', 'best_dice', 'model_name')} \
        if isinstance(checkpoint, dict) else {}
    return model.eval(), info

class ImageNormPooled(nn.Module):
    BLOCK = 16

    def forward(self, x):
        def mean(t):
            return F.avg_pool2d(t, self.BLOCK).mean((2, 3), keepdim=True)
        inside = (x.amax(1, keepdim=True) > -1.6).to(x.dtype)
        share = mean(inside).clamp_min(1.0 / (x.shape[2] * x.shape[3]))
        centre = mean(x * inside) / share
        var = mean((x - centre).square() * inside) / share
        return (x - centre) / (var + 0.01).sqrt()

class FoldedHead(nn.Module):
    def __init__(self, head, gain):
        super().__init__()
        weight, bias = head.conv.weight, head.conv.bias
        self.conv = nn.Conv2d(weight.shape[1] * head.turns, 1, 1)
        with torch.no_grad():
            self.conv.weight.copy_(gain * weight.repeat_interleave(head.turns, dim=1))
            self.conv.bias.copy_(gain * bias)

    def forward(self, x, size):
        return F.interpolate(self.conv(x), size=size, mode='bilinear', align_corners=False)

def folded_conv(layer):
    with torch.no_grad():
        kernel, bn = layer.kernel(), layer.bn
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        shift = bn.bias - bn.running_mean * scale
        turns = kernel.shape[0] // scale.numel()
        scale, shift = scale.repeat_interleave(turns), shift.repeat_interleave(turns)
        conv = nn.Conv2d(kernel.shape[1], kernel.shape[0], kernel.shape[-1], padding=kernel.shape[-1] // 2)
        conv.weight.copy_(kernel * scale[:, None, None, None])
        conv.bias.copy_(shift)
    return conv

def fold_polyporient(model):
    from models.polyporient import HEAD_GAIN, Head, ImageNorm, OrientedConv
    for name, module in list(model.named_modules()):
        for child, sub in list(module.named_children()):
            if isinstance(sub, OrientedConv):
                module._modules[child] = folded_conv(sub)
            elif isinstance(sub, Head):
                module._modules[child] = FoldedHead(sub, HEAD_GAIN)
            elif isinstance(sub, ImageNorm):
                module._modules[child] = ImageNormPooled()
    left = [type(m).__name__ for m in model.modules() if isinstance(m, (OrientedConv, Head, ImageNorm))]
    assert not left, left
    return model.eval()

def sample_images(data, per_set):
    sys.path.insert(0, str(HERE.parent / 'polyp_edge'))
    import edge_eval
    chosen = []
    for dataset in edge_eval.TEST_SETS:
        items = edge_eval.pairs(data, dataset)
        step = max(1, len(items) // per_set)
        chosen += [(dataset, *items[i]) for i in range(0, len(items), step)][:per_set]
    return chosen

def onnx_report(path):
    import onnx
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    ops = collections.Counter(n.op_type for n in model.graph.node)
    pool_indices = sum(1 for n in model.graph.node if n.op_type == 'MaxPool' and len(n.output) > 1)
    risky = sorted(set(ops) & RISKY_OPS) + (['MaxPool with indices'] if pool_indices else [])
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(model.graph.input) + list(model.graph.output)}
    weights = sum(int(np.prod(t.dims)) for t in model.graph.initializer) + sum(
        int(np.prod(a.t.dims)) for n in model.graph.node if n.op_type == 'Constant'
        for a in n.attribute if a.name == 'value')
    return dict(opset=[o.version for o in model.opset_import if o.domain in ('', 'ai.onnx')][0],
                ops=dict(sorted(ops.items())), risky_ops=risky, io_shapes=shapes, onnx_weights=weights)

def fp16_check(model, images, edge_eval):
    import copy
    half = copy.deepcopy(model).half()
    worst, nonfinite = 0.0, 0
    with torch.no_grad():
        for _, image, mask in images:
            x = torch.from_numpy(edge_eval.load_image(image))
            gt = edge_eval.load_mask(mask)
            full = model(x).float().numpy()
            low = half(x.half()).float().numpy()
            if not np.isfinite(low).all():
                nonfinite += 1
                worst = 1.0
                continue
            d_full = edge_eval.scores(edge_eval.postprocess(full, *gt.shape), gt)[0]
            d_low = edge_eval.scores(edge_eval.postprocess(low, *gt.shape), gt)[0]
            worst = max(worst, abs(d_full - d_low))
    return dict(images=len(images), worst_dice_change=worst, non_finite_outputs=nonfinite)

def notebook_table(table_csv, registry):
    with open(table_csv, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['registry'] == registry:
                return row
    return None

def export_one(name, args, edge_eval, images):
    import onnxruntime as ort
    weights = Path(args.weights) / MODELS[name]
    started = time.time()
    model, info = load(name, weights)
    reference = Last(model).eval()
    deployed = Last(fold_polyporient(load(name, weights)[0]) if name.startswith('polyporient') else model).eval()
    entry = dict(model=name, weights=weights.name, weights_sha256=sha256(weights), checkpoint=info,
                 params=sum(p.numel() for p in model.parameters()),
                 folded=name.startswith('polyporient'))

    with torch.no_grad():
        gap = 0.0
        for _, image, _ in images:
            x = torch.from_numpy(edge_eval.load_image(image))
            gap = max(gap, float((reference(x) - deployed(x)).abs().max()))
    entry['fold_max_abs_logit_diff'] = gap if entry['folded'] else None

    path = Path(args.package) / 'onnx' / f'{name}.onnx'
    path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.from_numpy(edge_eval.load_image(images[0][1]))
    torch.onnx.export(deployed, (x,), str(path), dynamo=False, opset_version=OPSET, do_constant_folding=True,
                      input_names=['input'], output_names=['output'])
    entry.update(onnx=path.name, onnx_mb=round(path.stat().st_size / 2 ** 20, 2), onnx_sha256=sha256(path),
                 **onnx_report(path))

    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    with torch.no_grad():
        gap, scale = 0.0, 0.0
        for _, image, _ in images:
            x = edge_eval.load_image(image)
            torch_out = reference(torch.from_numpy(x)).numpy()
            onnx_out = session.run(None, {'input': x})[0]
            gap, scale = max(gap, float(np.abs(torch_out - onnx_out).max())), max(scale, float(np.abs(torch_out).max()))
    entry.update(ort_max_abs_logit_diff=gap, max_abs_logit=scale)

    printed = notebook_table(args.table, name)
    if printed:
        entry['display'] = printed['model']
        entry['gmacs_352'] = float(printed['GMACs_352'])
        entry['notebook'] = {d: float(printed[f'{d}_mDice']) for d in (*edge_eval.TEST_SETS, 'Mean')}

    if name in args.skip_full_ort:
        entry['pc_onnxruntime'] = None
        entry['full_ort_skipped'] = 'onnxruntime on this CPU takes about 10 s per image for this model; step 4 only'
        return finish(entry, deployed, images, edge_eval, started)
    rows = []
    for dataset in edge_eval.TEST_SETS:
        for image, mask in edge_eval.pairs(args.data, dataset):
            gt = edge_eval.load_mask(mask)
            logits = session.run(None, {'input': edge_eval.load_image(image)})[0]
            dice, iou, mae = edge_eval.scores(edge_eval.postprocess(logits, *gt.shape), gt)
            rows.append(dict(dataset=dataset, image=os.path.basename(image), dice=dice, iou=iou, mae=mae))
    out = Path(args.package) / 'reference' / f'{name}_pc.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, ['dataset', 'image', 'dice', 'iou', 'mae'])
        writer.writeheader()
        writer.writerows(rows)
    table = edge_eval.summarise(rows)
    entry['pc_onnxruntime'] = table
    if 'notebook' in entry:
        entry['gap_to_notebook'] = max(abs(table[d]['dice'] - entry['notebook'][d]) for d in entry['notebook'])
    return finish(entry, deployed, images, edge_eval, started)

def finish(entry, deployed, images, edge_eval, started):
    try:
        entry['fp16_cpu_check'] = fp16_check(deployed, images, edge_eval)
    except Exception as error:
        entry['fp16_cpu_check'] = dict(error=f'{type(error).__name__}: {str(error)[:200]}')
    entry['seconds'] = round(time.time() - started, 1)
    return entry

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', required=True, help='folder holding CVC-300, ..., Kvasir')
    parser.add_argument('--table', required=True, help='paper/data/baseline_metrics_seed42.csv (scores printed by the training runs)')
    parser.add_argument('--package', required=True)
    parser.add_argument('--models', nargs='+', default=[m for m in MODELS if m not in ('cmunext', 'fast_scnn')])
    parser.add_argument('--per_set', type=int, default=4, help='images per test set for the quick checks')
    parser.add_argument('--skip_full_ort', nargs='*', default=[],
                        help='models whose 798-image onnxruntime run (step 5) is skipped: too slow on this CPU')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    sys.path.insert(0, str(HERE.parent / 'polyp_edge'))
    import edge_eval
    torch.set_grad_enabled(False)
    images = sample_images(args.data, args.per_set)
    manifest_path = Path(args.package) / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {'models': {}}
    import subprocess
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=args.repo, capture_output=True, text=True).stdout.strip()
    manifest.update(repo_commit=commit, opset=OPSET, input='input 1x3x352x352 float32, ImageNet-normalised RGB',
                    output='output: logits of the map the Evaluator scores', torch=torch.__version__)
    for name in args.models:
        try:
            entry = export_one(name, args, edge_eval, images)
        except Exception as error:
            entry = dict(model=name, failed=f'{type(error).__name__}: {str(error)[:500]}')
        manifest['models'][name] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
        brief = {k: entry.get(k) for k in ('failed', 'risky_ops', 'fold_max_abs_logit_diff', 'ort_max_abs_logit_diff',
                                           'gap_to_notebook', 'fp16_cpu_check', 'onnx_mb', 'seconds')}
        print(name, json.dumps(brief, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
