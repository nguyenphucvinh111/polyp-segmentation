import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')
SHORT = {'CVC-300': 'C300', 'CVC-ClinicDB': 'Clinic', 'CVC-ColonDB': 'Colon', 'ETIS-LaribPolypDB': 'ETIS', 'Kvasir': 'Kvasir'}

DEFINITIONS = [
    '- **Params (M)**: learned parameters of the trained PyTorch model (millions), counted by code.',
    '- **Weights in ONNX (M)**: values stored in the exported ONNX file, i.e. what the engine has to hold. Equal to the '
    'parameters for the baselines (minus the folded BatchNorm statistics); larger for PolypOrient, whose oriented kernels '
    'and shared BatchNorm are folded into plain convolutions before export (re-parameterisation).',
    '- **Size (MB)**: on-disk size of the serialized TensorRT engine file (`engines/<model>_<precision>.engine`), in MB '
    '(2^20 bytes). It holds the weights in that precision plus the kernels TensorRT selected for this device. It is '
    'not the parameter count, not the PyTorch checkpoint and not memory at run time.',
    '- **ONNX (MB)**: size of the FP32 ONNX file the engine was built from.',
    '- **Peak GPU mem. (MiB)**: device memory TensorRT allocates for the engine, weights + activation scratch, as '
    'TensorRT reports it once the execution context exists (`[MemUsageChange] ... IExecutionContext creation: ... now: '
    'GPU b (MiB)` in the `trtexec` log); batch 1, 352x352. The 2 MB of input/output buffers come on top.',
    '- **Process RAM rise (MB)**: highest used RAM (tegrastats, 100 ms sampling) during the whole `trtexec` run minus '
    'the idle level. CPU and GPU share the Jetson\'s RAM, so this is the footprint of a whole inference process; it is '
    'dominated by CUDA and TensorRT loading their libraries and kernels, varies by tens of MB from run to run, and is '
    'not a property of the model: for information only.',
    '- **Act. (MB)**: activation (scratch) memory the engine requests, from TensorRT (`device_memory_size`).',
    '- **GPU (ms)**: engine compute time per frame from `trtexec` (CUDA graph), median (99th percentile).',
    '- **Latency (ms)**: `trtexec` latency per frame = copy in + compute + copy out, median (99th percentile).',
    '- **FPS**: `trtexec` throughput, batch 1.',
    '- **E2E (ms) / E2E FPS**: one frame through the whole pipeline on the device: resize + normalise (NumPy), copy in, '
    'engine, copy out, resize to the image size + sigmoid + min-max; mean over the 798 test images. File decoding not '
    'included (a camera frame is already decoded).',
    '- **Power (W)**: mean of the module input rail VDD_IN (whole module) during the steady part of `trtexec`; '
    '**Idle (W)**: same rail at rest just before. **Energy (mJ/frame)** = Power / FPS.',
    '- **Dice PyTorch**: the trained model in PyTorch FP32 on the PC, same weights, same pipeline '
    '(`reference/<model>_torch.csv`). **Δ vs PyTorch**: mDice on the device minus mDice of PyTorch (macro mean of the '
    'five sets); **max |Δ| image**: largest per-image Dice change; **max logit diff**: largest absolute difference of '
    'the raw logits on the images saved in `reference/<model>_torch_logits.npz`; **flipped px (%)**: largest share of '
    'pixels whose binary mask differs from PyTorch on those images.',
]

MEMORY = re.compile(r'\[MemUsageChange\][^:]*IExecutionContext[^:]*:.*?now: CPU \d+, GPU (\d+) \(MiB\)')

def gpu_memory_mib(log):
    try:
        found = MEMORY.findall(Path(log).read_text(encoding='utf-8', errors='replace'))
    except OSError:
        return None
    return max(int(g) for g in found) if found else None

def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d

def row_of(result, info, results):
    acc, trt = result.get('accuracy') or {}, result.get('trtexec') or {}
    torch_mean = get(acc, 'vs_torch', 'reference_table', 'Mean', 'dice')
    device = get(acc, 'table', 'Mean', 'dice')
    fps = get(trt, 'summary', 'throughput_fps')
    power = get(trt, 'power', 'power_w')
    temps = get(trt, 'power', 'temp_max_c') or {}
    flipped = get(result, 'logits_vs_torch', 'max_pixels_flipped')
    return {
        'model': result['model'], 'name': info.get('display', result['model']), 'precision': result['precision'],
        'params_M': info['params'] / 1e6 if info.get('params') else None,
        'onnx_weights_M': info['onnx_weights'] / 1e6 if info.get('onnx_weights') else None,
        'GMACs': info.get('gmacs_352'),
        'size_MB': result.get('file_mb'), 'onnx_MB': info.get('onnx_mb'),
        'peak_gpu_MiB': gpu_memory_mib(results / 'logs' / f"{result['model']}_{result['precision']}_trtexec.log"),
        'process_ram_rise_MB': get(result, 'peak_memory_mb', 'peak_increase_mb'),
        'engine_mem_MB': result.get('cuda_free_memory_drop_mb'), 'activation_MB': result.get('activation_memory_mb'),
        'gpu_ms_median': get(trt, 'compute_ms', 'median'), 'gpu_ms_mean': get(trt, 'compute_ms', 'mean'),
        'gpu_ms_std': get(trt, 'compute_ms', 'std'), 'gpu_ms_p99': get(trt, 'compute_ms', 'p99'),
        'latency_ms_median': get(trt, 'latency_ms', 'median'), 'latency_ms_p99': get(trt, 'latency_ms', 'p99'),
        'throughput_fps': fps,
        'e2e_ms_mean': get(acc, 'end_to_end_ms', 'mean'), 'e2e_ms_p99': get(acc, 'end_to_end_ms', 'p99'),
        'e2e_fps': acc.get('end_to_end_fps'),
        'with_decode_fps': acc.get('with_decode_fps'), 'decode_ms': get(acc, 'pipeline_ms', 'decode', 'median'),
        'pre_ms': get(acc, 'pipeline_ms', 'preprocess', 'median'), 'infer_ms': get(acc, 'pipeline_ms', 'inference', 'median'),
        'post_ms': get(acc, 'pipeline_ms', 'postprocess', 'median'),
        'power_W': power, 'idle_W': get(result, 'idle_power', 'power_w'),
        'energy_mJ': result.get('energy_mj_per_frame'), 'dynamic_energy_mJ': result.get('dynamic_energy_mj_per_frame'),
        'fps_per_W': fps / power if fps and power else None,
        'gpu_util_mean': get(trt, 'power', 'gpu_util', 'mean'), 'gpu_MHz_min': get(trt, 'power', 'gpu_mhz', 'min'),
        'temp_max_C': max(temps.values()) if temps else None,
        'dice_torch': torch_mean, 'dice_device': device,
        'dice_change_vs_torch': device - torch_mean if device is not None and torch_mean is not None else None,
        'max_abs_image_dice_change_vs_torch': get(acc, 'vs_torch', 'max_abs_dice_change'),
        'images_changed_over_0.01_vs_torch': get(acc, 'vs_torch', 'images_changed_over_0.01'),
        'max_abs_logit_diff_vs_torch': get(result, 'logits_vs_torch', 'max_abs_logit_diff'),
        'max_pixels_flipped_pct_vs_torch': 100 * flipped if flipped is not None else None,
        'dice_change_vs_onnxruntime': get(acc, 'vs_pc', 'mean_dice_change'),
        'non_finite_images': acc.get('non_finite_images'),
        **{f'dice_{SHORT[s]}': get(acc, 'table', s, 'dice') for s in SETS},
        **{f'torch_dice_{SHORT[s]}': get(acc, 'vs_torch', 'reference_table', s, 'dice') for s in SETS},
    }

def fmt(value, digits=2, sign=False):
    if value is None:
        return '–'
    if isinstance(value, float):
        text = f'{value:+.{digits}f}' if sign else f'{value:.{digits}f}'
        return f'{0:.{digits}f}' if float(text) == 0 else text
    return str(value)

def latex(text):
    return str(text).replace('\\', r'\textbackslash{}').replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')

def demo_lines(results, names):
    lines = []
    for path in sorted((results / 'demo').glob('*.json')):
        d = json.loads(path.read_text(encoding='utf-8'))
        lines.append(f"| {names.get(d.get('model'), d.get('model'))} | {d.get('precision')} | {d.get('source_name', d.get('source'))} | {d.get('frames')} | "
                     f"{d.get('width')}×{d.get('height')} | {fmt(get(d, 'pipeline_fps'), 1)} | "
                     f"{fmt(get(d, 'ms', 'pipeline', 'mean'))} ({fmt(get(d, 'ms', 'pipeline', 'p99'))}) | "
                     f"{fmt(get(d, 'ms', 'inference', 'median'))} | {fmt(get(d, 'power_w'))} | {d.get('video')} |")
    if not lines:
        return []
    return ['', '## Video demo (demo_video.py)', '',
            'Pipeline FPS: decoded frame → resize + normalise → engine → mask at the frame size → overlay; writing the '
            'output video (software H.264) runs in another process and is not counted.', '',
            '| Model | Prec. | Source | Frames | Size | Pipeline FPS | Pipeline ms mean (p99) | Engine ms median | Power (W) | Output |',
            '|---|---|---|---:|---|---:|---:|---:|---:|---|', *lines]

def expanded(d, threshold=50.0):
    fine = d.get('stages_depth2') or []
    out = []
    for x in d['stages']:
        children = [c for c in fine if c['stage'].split('/')[0] == x['stage'] and '/' in c['stage']]
        if x['percent'] is not None and x['percent'] > threshold and len(children) > 1:
            covered = sum(c['ms'] for c in children)
            out += children
            if x['ms'] - covered > 1e-6:
                out.append({'stage': x['stage'] + '/(own ops)', 'ms': x['ms'] - covered,
                            'percent': x['percent'] * (x['ms'] - covered) / x['ms']})
        else:
            out.append(x)
    return out

def profile_sections(results, names, precision):
    found = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((results / 'profile').glob('*.json'))
             if not p.name.endswith(('_profile.json', '_layerinfo.json'))]
    found = [d for d in found if 'stages' in d]
    if not found:
        return [], []
    order = list(names)
    found.sort(key=lambda d: (order.index(d['model']) if d['model'] in order else 99, d['precision']))
    lines = ['', '## Peak GPU memory and per-layer profile (profile_layers.py)', '',
             'Peak GPU mem.: device memory TensorRT allocates for the engine (weights + activation scratch), from the '
             '`[MemUsageChange] ... now: GPU` line after the execution context is created. Profiled total: sum of the '
             'per-layer times with the profiler attached (it synchronises after every layer, so it is above the plain '
             'compute time measured without it).', '',
             '| Model | Prec. | Peak GPU mem. (MiB) | Engine layers | Plain compute ms (median) | Profiled total ms | Largest stages |',
             '|---|---|---:|---:|---:|---:|---|']
    for d in found:
        d['shown'] = expanded(d)
        top = sorted(d['shown'], key=lambda x: -x['ms'])[:3]
        lines.append(f"| {names.get(d['model'], d['model'])} | {d['precision']} | {fmt(d.get('trt_managed_gpu_mib'))} | "
                     f"{d.get('engine_layers')} | {fmt(d.get('compute_median_ms_without_profiler'), 3)} | "
                     f"{fmt(d.get('profiled_total_ms'), 3)} | " + ', '.join(f"{x['stage']} {x['percent']:.1f}%" for x in top) + ' |')
    tex = [r'\begin{table}[t]', r'\centering', r'\caption{Time per stage of the ' + precision.upper() +
           r' TensorRT engines (batch 1, 352$\times$352), from the per-layer profile of \texttt{trtexec}. '
           r'A stage is a module directly under the network; fused layers are assigned through the ONNX nodes they '
           r'compute. Share: fraction of the profiled time. Peak GPU memory: device memory allocated by TensorRT '
           r'(weights and activations).}', r'\label{tab:edge-profile}',
           r'\begin{tabular}{llrr}', r'\toprule', r'Model (peak GPU mem.) & Stage & Time (ms) & Share (\%) \\', r'\midrule']
    for d in [d for d in found if d['precision'] == precision]:
        lines += ['', f"### {names.get(d['model'], d['model'])} {d['precision']}: time per stage", '',
                  '| Stage | ms | % |', '|---|---:|---:|']
        lines += [f"| {x['stage']} | {x['ms']:.4f} | {x['percent']:.1f} |" for x in d['shown']]
        for i, x in enumerate(d['shown']):
            label = (f"{latex(names.get(d['model'], d['model']))} ({fmt(d.get('trt_managed_gpu_mib'))} MiB)" if i == 0 else '')
            stage = latex(x['stage'])
            tex.append(f"{label} & {stage} & {x['ms']:.3f} & {x['percent']:.1f} \\\\")
        tex.append(r'\midrule')
    if tex[-1] == r'\midrule':
        tex.pop()
    tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return lines, tex

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', default=str(HERE / 'results'))
    parser.add_argument('--precision', default='fp16', help='precision of the efficiency table in LaTeX')
    args = parser.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    results = Path(args.results)
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))['models']
    rows = []
    for path in sorted(results.glob('*.json')):
        if path.name in ('system.json',) or path.name.endswith('_times.json'):
            continue
        result = json.loads(path.read_text(encoding='utf-8'))
        if 'model' in result and 'precision' in result:
            rows.append(row_of(result, manifest.get(result['model'], {}), results))
    if not rows:
        raise SystemExit(f'no results in {results}')
    order = list(manifest)
    rows.sort(key=lambda r: (order.index(r['model']) if r['model'] in order else 99, r['precision']))
    with open(results / 'edge_summary.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    system = json.loads((results / 'system.json').read_text()) if (results / 'system.json').exists() else {}
    first = lambda text: (text or '').splitlines()[0] if text else None
    lines = ['# Edge benchmark', '', f"Device: {system.get('device')}  ", f"L4T: {first(system.get('l4t'))}  ",
             f"TensorRT: {system.get('tensorrt')}  CUDA: {first(system.get('cuda'))}  Power mode: {first(system.get('nvpmodel'))}",
             '', '## Speed and power', '',
             '| Model | Prec. | Params (M) | GMACs | GPU ms median (p99) | Latency ms median (p99) | FPS | E2E ms mean (p99) | E2E FPS | Power (W) | Idle (W) | mJ/frame | max temp (°C) |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['name']} | {r['precision']} | {fmt(r['params_M'], 3)} | {fmt(r['GMACs'])} | "
                     f"{fmt(r['gpu_ms_median'], 3)} ({fmt(r['gpu_ms_p99'], 3)}) | {fmt(r['latency_ms_median'], 3)} ({fmt(r['latency_ms_p99'], 3)}) | "
                     f"{fmt(r['throughput_fps'], 1)} | {fmt(r['e2e_ms_mean'])} ({fmt(r['e2e_ms_p99'])}) | {fmt(r['e2e_fps'], 1)} | "
                     f"{fmt(r['power_W'])} | {fmt(r['idle_W'])} | {fmt(r['energy_mJ'], 1)} | {fmt(r['temp_max_C'], 1)} |")
    lines += ['', '## Size and memory', '',
              '| Model | Prec. | Params (M) | Weights in ONNX (M) | Size: engine (MB) | ONNX (MB) | Peak GPU mem. (MiB) | Act. (MB) | Process RAM rise (MB) |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['name']} | {r['precision']} | {fmt(r['params_M'], 3)} | {fmt(r['onnx_weights_M'], 3)} | "
                     f"{fmt(r['size_MB'])} | {fmt(r['onnx_MB'])} | {fmt(r['peak_gpu_MiB'])} | {fmt(r['activation_MB'], 1)} | "
                     f"{fmt(r['process_ram_rise_MB'], 0)} |")
    lines += ['', '## Accuracy of the engine against PyTorch', '',
              '| Model | Prec. | Dice PyTorch | Dice device | Δ vs PyTorch | max |Δ| image | images |Δ|>0.01 | max logit diff | flipped px (%) | non-finite |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['name']} | {r['precision']} | {fmt(r['dice_torch'], 4)} | {fmt(r['dice_device'], 4)} | "
                     f"{fmt(r['dice_change_vs_torch'], 4, sign=True)} | {fmt(r['max_abs_image_dice_change_vs_torch'], 4)} | "
                     f"{fmt(r['images_changed_over_0.01_vs_torch'])} | {fmt(r['max_abs_logit_diff_vs_torch'], 4)} | "
                     f"{fmt(r['max_pixels_flipped_pct_vs_torch'], 3)} | {fmt(r['non_finite_images'])} |")
    names = {m: info.get('display', m) for m, info in manifest.items()}
    lines += demo_lines(results, names)
    profile_lines, profile_tex = profile_sections(results, names, args.precision)
    lines += profile_lines
    if profile_tex:
        (results / 'table_edge_profile.tex').write_text('\n'.join(profile_tex) + '\n', encoding='utf-8')
    problems = [f"- {r['name']} {r['precision']}: {r['non_finite_images']} images with NaN/inf output"
                for r in rows if r['non_finite_images']]
    problems += [f"- {r['name']} {r['precision']}: mDice differs from PyTorch by {r['dice_change_vs_torch']:+.4f}"
                 for r in rows if r['dice_change_vs_torch'] is not None and abs(r['dice_change_vs_torch']) > 0.002]
    problems += [f"- {r['name']} {r['precision']}: no PyTorch reference (reference/{r['model']}_torch.csv)"
                 for r in rows if r['dice_torch'] is None]
    lines += ['', 'Checks (mDice change from PyTorch above 0.002, non-finite outputs, missing reference):',
              *(problems or ['- none']), '', '## Column definitions', '', *DEFINITIONS]
    (results / 'edge_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    main_rows = [r for r in rows if r['precision'] == args.precision]
    device = str(system.get('device') or 'the Jetson').replace('_', r'\_')
    tex = [r'\begin{table*}[t]', r'\centering', r'\caption{Inference on ' + device + r' (' + (first(system.get('nvpmodel')) or 'power mode unknown')
           .replace('NV Power Mode: ', '').replace('_', r'\_') + r') with TensorRT ' + str(system.get('tensorrt')) +
           f' ({args.precision.upper()}, batch 1, 352$\\times$352). '
           r'Size: on-disk size of the serialized TensorRT engine (weights in ' + args.precision.upper() +
           r' and the selected kernels), not the parameter count. '
           r'Peak GPU mem.: device memory allocated by TensorRT for the engine (weights and activations), as reported '
           r'by TensorRT. '
           r'Latency: copy in + engine + copy out, median (99th percentile), \texttt{trtexec}; FPS: engine throughput; '
           r'E2E FPS: the whole per-frame pipeline on the device (resize, normalisation, inference, post-processing); '
           r'power: module input rail (VDD\_IN) under full load; energy = power / FPS. '
           r'$\Delta$: mDice of the engine minus mDice of the same model in PyTorch FP32.}', r'\label{tab:edge}',
           r'\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrrrr}', r'\toprule',
           r'Model & Params (M) & GMACs & Size (MB) & Peak GPU mem. (MiB) & Latency (ms) & FPS & E2E FPS & Power (W) & '
           r'Energy (mJ/frame) & mDice ($\Delta$) \\', r'\midrule']
    for r in main_rows:
        tex.append(f"{latex(r['name'])} & {fmt(r['params_M'], 3)} & {fmt(r['GMACs'])} & {fmt(r['size_MB'], 1)} & {fmt(r['peak_gpu_MiB'])} & "
                   f"{fmt(r['latency_ms_median'], 2)} ({fmt(r['latency_ms_p99'], 2)}) & {fmt(r['throughput_fps'], 0)} & "
                   f"{fmt(r['e2e_fps'], 1)} & {fmt(r['power_W'])} & {fmt(r['energy_mJ'], 1)} & "
                   f"{fmt(r['dice_device'], 4)} ({fmt(r['dice_change_vs_torch'], 4, sign=True)}) \\\\")
    tex += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    (results / 'table_edge.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')

    tex = [r'\begin{table}[t]', r'\centering', r'\caption{mDice of the same weights in PyTorch (FP32, PC) and as TensorRT '
           r'engines on the device. $\Delta$: change from PyTorch; max $|\Delta|$: largest change of one image (798 images).}',
           r'\label{tab:edge-accuracy}',
           r'\resizebox{\columnwidth}{!}{\begin{tabular}{ll' + 'r' * (len(SETS) + 3) + '}', r'\toprule',
           'Model & Run & ' + ' & '.join(SHORT[s] for s in SETS) + r' & Mean & $\Delta$ & max $|\Delta|$ \\', r'\midrule']
    for model in dict.fromkeys(r['model'] for r in rows):
        runs = [r for r in rows if r['model'] == model]
        torch_row = next((r for r in runs if r['dice_torch'] is not None), None)
        if torch_row:
            tex.append(f"{latex(torch_row['name'])} & PyTorch FP32 & " + ' & '.join(fmt(torch_row[f'torch_dice_{SHORT[s]}'], 4) for s in SETS) +
                       f" & {fmt(torch_row['dice_torch'], 4)} & -- & -- \\\\")
        for r in sorted(runs, key=lambda r: r['precision'] != 'fp32'):
            tex.append(f" & TensorRT {r['precision'].upper()} & " + ' & '.join(fmt(r[f'dice_{SHORT[s]}'], 4) for s in SETS) +
                       f" & {fmt(r['dice_device'], 4)} & {fmt(r['dice_change_vs_torch'], 4, sign=True)} & "
                       f"{fmt(r['max_abs_image_dice_change_vs_torch'], 4)} \\\\")
        tex.append(r'\midrule')
    if tex[-1] == r'\midrule':
        tex.pop()
    tex += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    (results / 'table_edge_accuracy.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nWritten: {results / "edge_summary.csv"}, edge_summary.md, table_edge.tex, table_edge_accuracy.tex')

if __name__ == '__main__':
    main()
