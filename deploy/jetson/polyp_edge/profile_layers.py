import argparse
import csv
import json
import re
import subprocess
from collections import OrderedDict, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ONNX_LAYER = re.compile(r'\[ONNX Layer: ([^\]]+)\]')
MODULE_PATH = re.compile(r'/model/[^\s\]\}+]+')
MEMORY = re.compile(r'\[MemUsageChange\]\s*([^:]+):.*?now: CPU (\d+), GPU (\d+) \(MiB\)')

def stage_of(node, depth=1):
    parts = node.strip().lstrip('/').split('/')
    if parts and parts[0] == 'model':
        parts = parts[1:]
    if len(parts) <= 1:
        return '(forward ops)'
    return '/'.join(parts[:min(depth, len(parts) - 1)])

def nodes_of(layer):
    nodes = ONNX_LAYER.findall(layer.get('Metadata') or '')
    if not nodes:
        name = (layer.get('Name') or '').replace('...', ' ')
        nodes = MODULE_PATH.findall(name)
    return nodes

def assign(layers, depth):
    out = {}
    for layer in layers:
        nodes = nodes_of(layer)
        stages = list(OrderedDict.fromkeys(stage_of(n, depth) for n in nodes)) or ['(input/output copies)']
        out[layer['Name']] = {s: 1.0 / len(stages) for s in stages}
    return out

def load_layers(path):
    data = json.loads(Path(path).read_text())
    layers = data['Layers'] if isinstance(data, dict) else data
    return [layer if isinstance(layer, dict) else {'Name': str(layer)} for layer in layers]

def load_profile(path):
    entries = json.loads(Path(path).read_text())
    count = next((e['count'] for e in entries if 'count' in e), None)
    return count, [e for e in entries if 'name' in e]

def summarise(layers, profile, depth):
    shares = assign(layers, depth)
    kind = {layer['Name']: layer.get('LayerType', '') for layer in layers}
    stages, order = defaultdict(float), []
    rows = []
    for entry in profile:
        name, ms = entry['name'], float(entry.get('averageMs', 0.0))
        split = shares.get(name) or {'(unmatched)': 1.0}
        for stage, share in split.items():
            if stage not in stages:
                order.append(stage)
            stages[stage] += ms * share
        rows.append({'layer': name, 'type': kind.get(name, ''), 'average_ms': ms,
                     'median_ms': float(entry.get('medianMs', ms)), 'percent': float(entry.get('percentage', 0.0)),
                     'stages': ';'.join(f'{s}:{v:.2f}' for s, v in split.items())})
    total = sum(stages.values())
    table = [{'stage': s, 'ms': stages[s], 'percent': 100 * stages[s] / total if total else None} for s in order]
    return rows, table, total

def memory_from_log(text):
    events = [(what.strip(), int(cpu), int(gpu)) for what, cpu, gpu in MEMORY.findall(text)]
    context = [gpu for what, _, gpu in events if 'IExecutionContext' in what]
    engine = re.search(r'Loaded engine size:\s*([\d.]+)\s*MiB', text)
    return {'trt_managed_gpu_mib': max(context) if context else (max(g for _, _, g in events) if events else None),
            'events': events, 'loaded_engine_mib': float(engine.group(1)) if engine else None}

def compute_from_log(text):
    m = re.search(r'GPU Compute Time:.*?median = ([\d.]+) ms', text)
    return float(m.group(1)) if m else None

def run(model, precision, out, seconds, reanalyse=False):
    tag = f'{model}_{precision}'
    engine = HERE / 'engines' / f'{tag}.engine'
    profile, layer_info = out / f'{tag}_profile.json', out / f'{tag}_layerinfo.json'
    command = ['trtexec', f'--loadEngine={engine}', '--warmUp=1000', f'--duration={seconds}', '--separateProfileRun',
               '--dumpProfile', f'--exportProfile={profile}', f'--exportLayerInfo={layer_info}',
               '--profilingVerbosity=detailed', '--useSpinWait']
    if reanalyse:
        if not (profile.exists() and layer_info.exists() and (out / f'{tag}_trtexec.log').exists()):
            print(f'[skip] {tag}: no earlier profile in {out}')
            return None
        log = (out / f'{tag}_trtexec.log').read_text(encoding='utf-8', errors='replace')
        earlier = out / f'{tag}.json'
        if earlier.exists():
            command = json.loads(earlier.read_text(encoding='utf-8')).get('command', command)
    else:
        if not engine.exists():
            print(f'[skip] {tag}: no engine')
            return None
        done = subprocess.run(command, capture_output=True, text=True)
        log = done.stdout + done.stderr
        (out / f'{tag}_trtexec.log').write_text(log, encoding='utf-8')
        if done.returncode != 0 or not profile.exists() or not layer_info.exists():
            print(f'[FAILED] {tag}: trtexec returned {done.returncode}; see {out / (tag + "_trtexec.log")}')
            return None
    layers = load_layers(layer_info)
    count, entries = load_profile(profile)
    rows, stages, total = summarise(layers, entries, depth=1)
    _, fine, _ = summarise(layers, entries, depth=2)
    with open(out / f'{tag}_layers.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(out / f'{tag}_stages.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, ['depth', 'stage', 'ms', 'percent'])
        writer.writeheader()
        writer.writerows([{'depth': 1, **s} for s in stages] + [{'depth': 2, **s} for s in fine])
    result = {'model': model, 'precision': precision, 'engine_layers': len(layers), 'profiled_layers': len(entries),
              'profile_iterations': count, 'profiled_total_ms': total,
              'compute_median_ms_without_profiler': compute_from_log(log),
              'stages': stages, 'stages_depth2': fine, **memory_from_log(log),
              'command': command if isinstance(command, str) else ' '.join(command)}
    (out / f'{tag}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    top = sorted(stages, key=lambda s: -s['ms'])[:4]
    print(f"{tag}: {len(layers)} engine layers, profiled {total:.3f} ms (plain compute "
          f"{result['compute_median_ms_without_profiler']} ms), TensorRT GPU memory {result['trt_managed_gpu_mib']} MiB; "
          + ', '.join(f"{s['stage']} {s['percent']:.0f}%" for s in top))
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', nargs='+', help='default: models.txt')
    parser.add_argument('--precisions', nargs='+', default=['fp16', 'fp32'], choices=['fp16', 'fp32'])
    parser.add_argument('--duration', type=int, default=5, help='seconds of each of the two trtexec runs')
    parser.add_argument('--out', default=str(HERE / 'results' / 'profile'))
    parser.add_argument('--reanalyse', action='store_true',
                        help='recompute the tables from the files of an earlier run, without running trtexec')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = args.models or [line.split('#')[0].strip() for line in (HERE / 'models.txt').read_text().splitlines()
                             if line.split('#')[0].strip()]
    for model in models:
        for precision in args.precisions:
            run(model, precision, out, args.duration, args.reanalyse)

if __name__ == '__main__':
    main()
