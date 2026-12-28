import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_onnx

def reference_one(name, args, edge_eval):
    weights = Path(args.weights) / export_onnx.MODELS[name]
    model, info = export_onnx.load(name, weights)
    model = export_onnx.Last(model).eval()
    started = time.time()
    rows = []
    for dataset in edge_eval.TEST_SETS:
        for image, mask in edge_eval.pairs(args.data, dataset):
            gt = edge_eval.load_mask(mask)
            logits = model(torch.from_numpy(edge_eval.load_image(image))).numpy()
            dice, iou, mae = edge_eval.scores(edge_eval.postprocess(logits, *gt.shape), gt)
            rows.append(dict(dataset=dataset, image=os.path.basename(image), dice=dice, iou=iou, mae=mae))
    out = Path(args.package) / 'reference'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f'{name}_torch.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, ['dataset', 'image', 'dice', 'iou', 'mae'])
        writer.writeheader()
        writer.writerows(rows)

    names, logits = [], []
    for dataset, image, _ in export_onnx.sample_images(args.data, args.per_set):
        names.append(f'{dataset}/{os.path.basename(image)}')
        logits.append(model(torch.from_numpy(edge_eval.load_image(image))).numpy().reshape(352, 352))
    np.savez_compressed(out / f'{name}_torch_logits.npz', names=np.array(names), logits=np.stack(logits).astype(np.float32))
    return {'weights': weights.name, 'weights_sha256': export_onnx.sha256(weights), 'checkpoint': info,
            'params': sum(p.numel() for p in model.parameters()), 'table': edge_eval.summarise(rows),
            'logit_images': names, 'seconds': round(time.time() - started, 1)}

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--package', required=True)
    parser.add_argument('--models', nargs='+', help='default: <package>/models.txt')
    parser.add_argument('--per_set', type=int, default=2, help='images per test set whose logits are saved')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    sys.path.insert(0, str(Path(args.package).resolve()))
    import edge_eval
    torch.set_grad_enabled(False)
    models = args.models or [line.split('#')[0].strip() for line in
                             (Path(args.package) / 'models.txt').read_text().splitlines() if line.split('#')[0].strip()]
    summary_path = Path(args.package) / 'reference' / 'torch_reference.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {'models': {}}
    summary.update(torch=torch.__version__, numpy=np.__version__, device='cpu', dtype='float32',
                   cpu=platform.processor(), threads=torch.get_num_threads(),
                   note='trained model as trained (PolypOrient not folded); same pipeline as polyp_edge/edge_eval.py')
    for name in models:
        try:
            entry = reference_one(name, args, edge_eval)
        except Exception as error:
            entry = {'failed': f'{type(error).__name__}: {str(error)[:500]}'}
        summary['models'][name] = entry
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        mean = (entry.get('table') or {}).get('Mean', {}).get('dice')
        print(name, 'failed: ' + entry['failed'] if 'failed' in entry else f'Dice {mean:.4f}  {entry["seconds"]} s',
              flush=True)

if __name__ == '__main__':
    main()
