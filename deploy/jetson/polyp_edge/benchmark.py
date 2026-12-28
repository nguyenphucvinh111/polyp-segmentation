import argparse
import csv
import ctypes
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'pylib')]
import numpy as np

import edge_eval

class Cuda:
    H2D, D2H = 1, 2

    def __init__(self):
        names = ['libcudart.so', '/usr/local/cuda/lib64/libcudart.so', 'libcudart.so.12', 'libcudart.so.11.0']
        for name in names:
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise RuntimeError('libcudart.so not found: is CUDA installed (JetPack)?')
        v = ctypes.c_void_p
        for fn, args in [('cudaMalloc', [ctypes.POINTER(v), ctypes.c_size_t]), ('cudaFree', [v]),
                         ('cudaMemcpyAsync', [v, v, ctypes.c_size_t, ctypes.c_int, v]),
                         ('cudaStreamCreate', [ctypes.POINTER(v)]), ('cudaStreamDestroy', [v]),
                         ('cudaStreamSynchronize', [v]),
                         ('cudaMemGetInfo', [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)])]:
            getattr(self.lib, fn).argtypes = args
            getattr(self.lib, fn).restype = ctypes.c_int

    def check(self, code, what):
        if code != 0:
            raise RuntimeError(f'{what} failed with CUDA error {code}')

    def malloc(self, size):
        ptr = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(ptr), size), 'cudaMalloc')
        return ptr.value

    def stream(self):
        s = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(s)), 'cudaStreamCreate')
        return s.value

    def copy(self, dst, src, size, kind, stream):
        self.check(self.lib.cudaMemcpyAsync(dst, src, size, kind, stream), 'cudaMemcpyAsync')

    def sync(self, stream):
        self.check(self.lib.cudaStreamSynchronize(stream), 'cudaStreamSynchronize')

    def free_memory_mb(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.check(self.lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)), 'cudaMemGetInfo')
        return free.value / 2 ** 20, total.value / 2 ** 20

class TrtRunner:
    def __init__(self, path):
        import tensorrt as trt
        self.trt, self.cuda = trt, Cuda()
        free_before, _ = self.cuda.free_memory_mb()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f'could not load {path}: built with another TensorRT version or device?')
        self.context = self.engine.create_execution_context()
        self.stream = self.cuda.stream()
        self.v3 = hasattr(self.engine, 'num_io_tensors')
        self.inputs, self.outputs = [], []
        if self.v3:
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.engine.get_tensor_shape(name))
                dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
                is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                self._add(name, shape, dtype, is_input)
                self.context.set_tensor_address(name, self.device[-1])
        else:
            for i in range(self.engine.num_bindings):
                name = self.engine.get_binding_name(i)
                shape = tuple(self.engine.get_binding_shape(i))
                dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(i)))
                self._add(name, shape, dtype, self.engine.binding_is_input(i))
        assert len(self.inputs) == 1 and len(self.outputs) == 1, (self.inputs, self.outputs)
        size = getattr(self.engine, 'device_memory_size_v2', None)
        self.activation_mb = (size if size is not None else self.engine.device_memory_size) / 2 ** 20
        self.free_drop_mb = free_before - self.cuda.free_memory_mb()[0]

    def _add(self, name, shape, dtype, is_input):
        if not hasattr(self, 'device'):
            self.device = []
        if any(d < 0 for d in shape):
            raise RuntimeError(f'{name} has a dynamic shape {shape}; build the engine with a fixed shape')
        nbytes = int(np.prod(shape)) * dtype.itemsize
        self.device.append(self.cuda.malloc(nbytes))
        (self.inputs if is_input else self.outputs).append((name, shape, dtype, nbytes, self.device[-1]))
        if not is_input:
            self.host_out = np.empty(shape, dtype)

    def __call__(self, x):
        name, shape, dtype, nbytes, ptr = self.inputs[0]
        x = np.ascontiguousarray(x, dtype=dtype).reshape(shape)
        self.cuda.copy(ptr, x.ctypes.data, nbytes, Cuda.H2D, self.stream)
        if self.v3:
            self.context.execute_async_v3(self.stream)
        else:
            self.context.execute_async_v2(bindings=self.device, stream_handle=self.stream)
        _, _, _, out_bytes, out_ptr = self.outputs[0]
        self.cuda.copy(self.host_out.ctypes.data, out_ptr, out_bytes, Cuda.D2H, self.stream)
        self.cuda.sync(self.stream)
        return self.host_out.astype(np.float32)

class OrtRunner:
    def __init__(self, path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        self.activation_mb = self.free_drop_mb = None

    def __call__(self, x):
        return self.session.run(None, {self.session.get_inputs()[0].name: x})[0]

RAIL = re.compile(r'\b((?:VDD|VIN|POM)_[A-Z0-9_]+)\s+(\d+)(?:mW)?/(\d+)(?:mW)?')
TEMP = re.compile(r'\b([A-Za-z][A-Za-z0-9_]*)@(-?\d+(?:\.\d+)?)C\b')
GPU = re.compile(r'GR3D_FREQ\s+(\d+)%(?:@\[?(\d+)\]?)?')
RAM = re.compile(r'\bRAM\s+(\d+)/(\d+)MB')

def parse_tegrastats(line):
    sample = {'rails_mw': {name: int(now) for name, now, _ in RAIL.findall(line)},
              'temps_c': {name.lower(): float(t) for name, t in TEMP.findall(line)}}
    gpu = GPU.search(line)
    if gpu:
        sample['gpu_util'] = int(gpu.group(1))
        if gpu.group(2):
            sample['gpu_mhz'] = int(gpu.group(2))
    ram = RAM.search(line)
    if ram:
        sample['ram_mb'] = int(ram.group(1))
    return sample

class Tegrastats:
    def __init__(self, interval_ms=100):
        self.binary = shutil.which('tegrastats') or ('/usr/bin/tegrastats' if os.path.exists('/usr/bin/tegrastats') else None)
        self.interval_ms, self.samples, self.process = interval_ms, [], None

    def start(self):
        self.samples = []
        if not self.binary:
            return self
        command = [self.binary, '--interval', str(self.interval_ms)]
        if shutil.which('stdbuf'):
            command = ['stdbuf', '-oL'] + command
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def _read(self):
        for line in self.process.stdout:
            self.samples.append((time.monotonic(), parse_tegrastats(line)))

    def stop(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        return self

    def summary(self, start=None, end=None):
        chosen = [s for t, s in self.samples if (start is None or t >= start) and (end is None or t <= end)]
        if not chosen:
            return None
        rails = sorted({r for s in chosen for r in s['rails_mw']})
        out = {'samples': len(chosen),
               'rails_w': {r: statistics.mean(s['rails_mw'][r] for s in chosen if r in s['rails_mw']) / 1000
                           for r in rails}}
        temps = sorted({k for s in chosen for k in s['temps_c']})
        out['temp_max_c'] = {k: max(s['temps_c'][k] for s in chosen if k in s['temps_c']) for k in temps}
        for key in ('gpu_util', 'gpu_mhz', 'ram_mb'):
            values = [s[key] for s in chosen if key in s]
            if values:
                out[key] = {'mean': statistics.mean(values), 'min': min(values), 'max': max(values)}
        main = 'VDD_IN' if 'VDD_IN' in rails else (rails[0] if rails else None)
        out['main_rail'] = main
        out['power_w'] = out['rails_w'].get(main) if main else None
        return out

def trtexec_binary():
    return shutil.which('trtexec') or next((p for p in ('/usr/src/tensorrt/bin/trtexec',) if os.path.exists(p)), None)

def parse_trtexec(text):
    out = {}
    m = re.search(r'Throughput:\s*([\d.eE+-]+)\s*qps', text)
    if m:
        out['throughput_fps'] = float(m.group(1))
    for key, label in (('latency', 'Latency'), ('gpu_compute', 'GPU Compute Time'), ('h2d', 'H2D Latency'),
                       ('d2h', 'D2H Latency'), ('enqueue', 'Enqueue Time')):
        m = re.search(rf'\]\s*{re.escape(label)}:\s*(.+)', text)
        if m:
            out[key] = {name: float(value) for name, value in
                        re.findall(r'(min|max|mean|median|percentile\(\d+(?:\.\d+)?%\))\s*=\s*([\d.eE+-]+)\s*ms', m.group(1))}
    return out

def stats(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    return {'n': int(values.size), 'mean': float(values.mean()), 'std': float(values.std(ddof=1)) if values.size > 1 else 0.0,
            'median': float(np.median(values)), 'p90': float(np.percentile(values, 90)),
            'p95': float(np.percentile(values, 95)), 'p99': float(np.percentile(values, 99)),
            'min': float(values.min()), 'max': float(values.max())}

def run_trtexec(engine, seconds, log_dir, tag, monitor, warmup_ms=3000):
    binary = trtexec_binary()
    if not binary:
        return {'error': 'trtexec not found (see deploy/jetson/README.md, step 1)'}
    times = log_dir / f'{tag}_times.json'
    command = [binary, f'--loadEngine={engine}', f'--warmUp={warmup_ms}', f'--duration={seconds}',
               '--useCudaGraph', '--useSpinWait', f'--exportTimes={times}']
    monitor.start()
    started = time.monotonic()
    done = subprocess.run(command, capture_output=True, text=True)
    ended = time.monotonic()
    monitor.stop()
    (log_dir / f'{tag}_trtexec.log').write_text(done.stdout + done.stderr, encoding='utf-8')
    result = {'command': ' '.join(command), 'returncode': done.returncode, 'summary': parse_trtexec(done.stdout)}
    if times.exists():
        try:
            entries = json.loads(times.read_text())
            result['compute_ms'] = stats([e['computeMs'] for e in entries if 'computeMs' in e])
            result['latency_ms'] = stats([e['latencyMs'] for e in entries if 'latencyMs' in e])
        except (ValueError, KeyError, TypeError) as error:
            result['times_error'] = str(error)
    result['power'] = monitor.summary(started + warmup_ms / 1000 + 2, ended - 1)
    result['whole_run'] = monitor.summary(started, ended)
    return result

def warm_file_cache(root):
    for dataset in edge_eval.TEST_SETS:
        for image, mask in edge_eval.pairs(root, dataset):
            Path(image).read_bytes()
            Path(mask).read_bytes()

def accuracy(runner, data, references, warmup=50):
    first = edge_eval.load_image(edge_eval.pairs(data, edge_eval.TEST_SETS[0])[0][0])
    for _ in range(warmup):
        runner(first)
    rows, stages = [], {'decode': [], 'preprocess': [], 'inference': [], 'postprocess': []}
    for dataset in edge_eval.TEST_SETS:
        for image, mask in edge_eval.pairs(data, dataset):
            t0 = time.perf_counter()
            picture = edge_eval.read_image(image)
            t1 = time.perf_counter()
            x = edge_eval.prepare(picture)
            t2 = time.perf_counter()
            logits = runner(x)
            t3 = time.perf_counter()
            gt = edge_eval.load_mask(mask)
            t4 = time.perf_counter()
            pred = edge_eval.postprocess(logits, *gt.shape)
            t5 = time.perf_counter()
            for key, value in (('decode', t1 - t0), ('preprocess', t2 - t1), ('inference', t3 - t2),
                               ('postprocess', t5 - t4)):
                stages[key].append(1000 * value)
            dice, iou, mae = edge_eval.scores(pred, gt)
            rows.append({'dataset': dataset, 'image': os.path.basename(image), 'dice': dice, 'iou': iou, 'mae': mae,
                         'finite': bool(np.isfinite(logits).all())})
    frame = [b + c + d for b, c, d in zip(stages['preprocess'], stages['inference'], stages['postprocess'])]
    with_decode = [a + t for a, t in zip(stages['decode'], frame)]
    result = {'table': edge_eval.summarise(rows), 'non_finite_images': sum(not r['finite'] for r in rows),
              'pipeline_ms': {k: stats(v) for k, v in stages.items()},
              'end_to_end_ms': stats(frame), 'end_to_end_fps': 1000.0 / statistics.mean(frame),
              'with_decode_ms': stats(with_decode), 'with_decode_fps': 1000.0 / statistics.mean(with_decode)}
    for key, path in references.items():
        compared = compare(rows, path)
        if compared:
            result[key] = compared
    return result, rows

def compare(rows, reference_csv):
    if not Path(reference_csv).exists():
        return None
    with open(reference_csv, encoding='utf-8') as f:
        ref = {(r['dataset'], r['image']): {k: float(r[k]) for k in ('dice', 'iou', 'mae')} for r in csv.DictReader(f)}
    paired = [(r, ref[r['dataset'], r['image']]) for r in rows if (r['dataset'], r['image']) in ref]
    if not paired:
        return None
    diff = np.array([r['dice'] - q['dice'] for r, q in paired])
    reference_rows = [dict(q, dataset=r['dataset']) for r, q in paired]
    return {'reference': Path(reference_csv).name, 'images': len(diff), 'mean_dice_change': float(diff.mean()),
            'mean_abs_dice_change': float(np.abs(diff).mean()), 'max_abs_dice_change': float(np.abs(diff).max()),
            'images_changed_over_0.01': int(np.sum(np.abs(diff) > 0.01)),
            'reference_table': edge_eval.summarise(reference_rows)}

def logit_check(runner, data, npz_path):
    if not Path(npz_path).exists():
        return None
    saved = np.load(npz_path, allow_pickle=False)
    abs_max, abs_mean, flipped, agreement_dice = [], [], [], []
    for name, reference in zip(saved['names'], saved['logits']):
        dataset, image = str(name).split('/', 1)
        pair = next(((i, m) for i, m in edge_eval.pairs(data, dataset) if os.path.basename(i) == image), None)
        if pair is None:
            continue
        logits = runner(edge_eval.load_image(pair[0])).reshape(reference.shape)
        diff = np.abs(logits.astype(np.float64) - reference)
        abs_max.append(float(diff.max()))
        abs_mean.append(float(diff.mean()))
        height, width = edge_eval.load_mask(pair[1]).shape
        ours = edge_eval.postprocess(logits[None, None], height, width) > 0.5
        theirs = edge_eval.postprocess(reference[None, None], height, width) > 0.5
        flipped.append(float(np.mean(ours != theirs)))
        both = ours.sum() + theirs.sum()
        agreement_dice.append(float(2 * np.logical_and(ours, theirs).sum() / both) if both else 1.0)
    if not abs_max:
        return None
    return {'images': len(abs_max), 'max_abs_logit_diff': max(abs_max), 'mean_abs_logit_diff': float(np.mean(abs_mean)),
            'max_pixels_flipped': max(flipped), 'mean_pixels_flipped': float(np.mean(flipped)),
            'min_mask_dice_vs_torch': min(agreement_dice)}

def cudart_version():
    real = os.path.realpath('/usr/local/cuda/lib64/libcudart.so')
    name = os.path.basename(real)
    return name[len('libcudart.so.'):] if name.startswith('libcudart.so.') else None

def system_info():
    def read(path):
        try:
            return Path(path).read_text(errors='replace').strip().strip('\x00')
        except OSError:
            return None

    def run(*command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    info = {'device': read('/proc/device-tree/model'), 'l4t': read('/etc/nv_tegra_release'),
            'kernel': platform.release(), 'python': platform.python_version(), 'numpy': np.__version__,
            'nvpmodel': run('nvpmodel', '-q'), 'jetpack': run('dpkg-query', '-W', '-f=${Version}', 'nvidia-jetpack'),
            'cuda': read('/usr/local/cuda/version.json') or run('nvcc', '--version') or cudart_version()}
    try:
        import tensorrt
        info['tensorrt'] = tensorrt.__version__
    except ImportError:
        info['tensorrt'] = None
    return info

def models_from_file(path):
    return [line.split('#')[0].strip() for line in Path(path).read_text().splitlines() if line.split('#')[0].strip()]

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', nargs='+', help='default: models.txt')
    parser.add_argument('--precisions', nargs='+', default=['fp16', 'fp32'], choices=['fp16', 'fp32'])
    parser.add_argument('--data', default=str(HERE / 'TestDataset'))
    parser.add_argument('--duration', type=int, default=30, help='seconds of trtexec timing per engine')
    parser.add_argument('--idle', type=int, default=10, help='seconds of idle power before each engine')
    parser.add_argument('--cooldown', type=int, default=20, help='seconds of rest before each idle measurement')
    parser.add_argument('--skip_accuracy', action='store_true')
    parser.add_argument('--skip_latency', action='store_true')
    parser.add_argument('--backend', choices=['trt', 'ort'], default='trt', help='ort: PC test of this script only')
    parser.add_argument('--out', default=str(HERE / 'results'))
    args = parser.parse_args()
    out = Path(args.out)
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    models = args.models or models_from_file(HERE / 'models.txt')
    info = system_info()
    (out / 'system.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('system:', json.dumps({k: (v.splitlines()[0] if isinstance(v, str) and v else v) for k, v in info.items()}))
    if not args.skip_accuracy:
        warm_file_cache(args.data)
    monitor = Tegrastats()
    if not monitor.binary:
        print('tegrastats not found: power is not measured')

    for model in models:
        for precision in (args.precisions if args.backend == 'trt' else ['onnx']):
            tag = f'{model}_{precision}'
            path = HERE / ('engines' if args.backend == 'trt' else 'onnx') / \
                (f'{tag}.engine' if args.backend == 'trt' else f'{model}.onnx')
            if not path.exists():
                print(f'[skip] {tag}: {path.name} not found (run build_engines.sh)')
                continue
            print(f'\n=== {tag} ===', flush=True)
            result = {'model': model, 'precision': precision, 'backend': args.backend, 'file': path.name,
                      'file_mb': path.stat().st_size / 2 ** 20, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
            previous = out / f'{tag}.json'
            if (args.skip_accuracy or args.skip_latency) and previous.exists():
                old = json.loads(previous.read_text(encoding='utf-8'))
                if old.get('file_mb') == result['file_mb']:
                    keep = ('idle_power', 'trtexec', 'peak_memory_mb', 'energy_mj_per_frame',
                            'dynamic_energy_mj_per_frame') if args.skip_latency else \
                        ('activation_memory_mb', 'cuda_free_memory_drop_mb', 'accuracy', 'logits_vs_torch')
                    result.update({k: old[k] for k in keep if k in old})
                    result['merged_with'] = old.get('started')
            if not args.skip_accuracy:
                runner = TrtRunner(path) if args.backend == 'trt' else OrtRunner(path)
                result['activation_memory_mb'] = runner.activation_mb
                result['cuda_free_memory_drop_mb'] = runner.free_drop_mb
                result['accuracy'], rows = accuracy(runner, args.data, {
                    'vs_torch': HERE / 'reference' / f'{model}_torch.csv',
                    'vs_pc': HERE / 'reference' / f'{model}_pc.csv'})
                result['logits_vs_torch'] = logit_check(runner, args.data, HERE / 'reference' / f'{model}_torch_logits.npz')
                del runner
                with open(out / f'{tag}_images.csv', 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                a = result['accuracy']
                print(f"  Dice {a['table'].get('Mean', {}).get('dice', float('nan')):.4f}"
                      f"  change vs PyTorch {(a.get('vs_torch') or {}).get('mean_dice_change', float('nan')):+.5f}"
                      f"  max logit diff {(result['logits_vs_torch'] or {}).get('max_abs_logit_diff', float('nan')):.4f}"
                      f"  end-to-end {a['end_to_end_fps']:.1f} FPS  engine memory {result['activation_memory_mb']:.1f} MB")
            if not args.skip_latency and args.backend == 'trt':
                time.sleep(args.cooldown)
                monitor.start()
                time.sleep(args.idle)
                monitor.stop()
                result['idle_power'] = monitor.summary()
                result['trtexec'] = run_trtexec(path, args.duration, out / 'logs', tag, monitor)
                t = result['trtexec']
                fps = t.get('summary', {}).get('throughput_fps')
                load = (t.get('power') or {}).get('power_w')
                idle = (result['idle_power'] or {}).get('power_w')
                idle_ram = ((result['idle_power'] or {}).get('ram_mb') or {}).get('mean')
                run_ram = ((t.get('whole_run') or {}).get('ram_mb') or {}).get('max')
                if idle_ram is not None and run_ram is not None:
                    result['peak_memory_mb'] = {'idle_ram_mb': idle_ram, 'peak_ram_mb': run_ram,
                                                'peak_increase_mb': run_ram - idle_ram,
                                                'sampling_ms': monitor.interval_ms}
                if fps and load:
                    result['energy_mj_per_frame'] = 1000 * load / fps
                    if idle:
                        result['dynamic_energy_mj_per_frame'] = 1000 * (load - idle) / fps
                print(f"  GPU compute median {(t.get('compute_ms') or {}).get('median')} ms"
                      f"  throughput {fps} FPS  power {load} W (idle {idle} W)"
                      f"  peak memory +{(result.get('peak_memory_mb') or {}).get('peak_increase_mb')} MB")
            (out / f'{tag}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
