import ctypes
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent.parent / 'polyp_edge'
sys.path.insert(0, str(PACKAGE))
import benchmark
import edge_eval

JP6 = ('12-23-2026 10:00:00 RAM 2232/7620MB (lfb 1x4MB) SWAP 0/3810MB (cached 0MB) CPU [1%@729,0%@729,0%@729,'
       '0%@729,0%@729,0%@729] EMC_FREQ 0%@2133 GR3D_FREQ 97%@[624] NVENC off NVDEC off NVJPG off NVJPG1 off VIC off '
       'OFA off APE 200 cpu@44.312C soc2@43.375C soc0@43.906C gpu@48.437C tj@49.312C soc1@43.531C '
       'VDD_IN 7520mW/6520mW VDD_CPU_GPU_CV 2485mW/2485mW VDD_SOC 1374mW/1374mW')
JP5 = ('RAM 1302/7620MB (lfb 1238x4MB) SWAP 0/3810MB (cached 0MB) CPU [0%@1510,0%@1510,0%@1510,0%@1510,off,off] '
       'EMC_FREQ 0%@2133 GR3D_FREQ 0%@[624] VIC_FREQ 115 APE 200 CPU@46.5C SOC2@43.937C SOC0@44.906C CV1@-256C '
       'GPU@44.218C tj@46.5C SOC1@44.468C CV2@-256C VDD_IN 4793mW/4793mW VDD_CPU_GPU_CV 641mW/641mW VDD_SOC 1442mW/1442mW')
R39 = ('01-01-1970 08:06:25 RAM 844/7485MB (lfb 5x4MB) SWAP 0/8192MB (cached 0MB) CPU [1%@729,0%@729,0%@1036,0%@1036,'
       '0%@729,0%@729] GR3D_FREQ 0% cpu@44.781C/44.781C soc2@44.781C/44.781C soc0@45.687C/45.687C gpu@47.562C/47.562C '
       'tj@47.562C/47.562C soc1@46.343C/46.343C VDD_IN 4480mW/4480mW/4480mW VDD_CPU_GPU_CV 519mW/519mW/519mW '
       'VDD_SOC 1360mW/1360mW/1360mW')
TRTEXEC = """[12/23/2026-10:00:00] [I] === Performance summary ===
[12/23/2026-10:00:00] [I] Throughput: 512.345 qps
[12/23/2026-10:00:00] [I] Latency: min = 1.86719 ms, max = 2.51172 ms, mean = 1.93365 ms, median = 1.92969 ms, percentile(90%) = 1.95312 ms, percentile(95%) = 1.96094 ms, percentile(99%) = 2.00781 ms
[12/23/2026-10:00:00] [I] Enqueue Time: min = 0.00366211 ms, max = 0.0429688 ms, mean = 0.00501 ms, median = 0.00488281 ms, percentile(90%) = 0.00561523 ms, percentile(95%) = 0.00585938 ms, percentile(99%) = 0.00732422 ms
[12/23/2026-10:00:00] [I] H2D Latency: min = 0.105957 ms, max = 0.150879 ms, mean = 0.1101 ms, median = 0.109863 ms, percentile(90%) = 0.112305 ms, percentile(95%) = 0.113281 ms, percentile(99%) = 0.117188 ms
[12/23/2026-10:00:00] [I] GPU Compute Time: min = 1.66406 ms, max = 2.29492 ms, mean = 1.71879 ms, median = 1.71484 ms, percentile(90%) = 1.73828 ms, percentile(95%) = 1.74609 ms, percentile(99%) = 1.78711 ms
[12/23/2026-10:00:00] [I] D2H Latency: min = 0.0981445 ms, max = 0.13208 ms, mean = 0.1045 ms, median = 0.104004 ms, percentile(90%) = 0.106445 ms, percentile(95%) = 0.107422 ms, percentile(99%) = 0.111328 ms
[12/23/2026-10:00:00] [I] Total Host Walltime: 30.0045 s
"""

class ParserTest(unittest.TestCase):
    def test_tegrastats_jetpack6(self):
        s = benchmark.parse_tegrastats(JP6)
        self.assertEqual(s['rails_mw'], {'VDD_IN': 7520, 'VDD_CPU_GPU_CV': 2485, 'VDD_SOC': 1374})
        self.assertEqual((s['gpu_util'], s['gpu_mhz'], s['ram_mb']), (97, 624, 2232))
        self.assertEqual(s['temps_c']['gpu'], 48.437)
        self.assertNotIn('RAM', s['rails_mw'])

    def test_tegrastats_jetpack5(self):
        s = benchmark.parse_tegrastats(JP5)
        self.assertEqual(s['rails_mw']['VDD_IN'], 4793)
        self.assertEqual(s['temps_c']['gpu'], 44.218)
        self.assertEqual(s['gpu_util'], 0)

    def test_tegrastats_l4t_r39(self):
        s = benchmark.parse_tegrastats(R39)
        self.assertEqual(s['rails_mw'], {'VDD_IN': 4480, 'VDD_CPU_GPU_CV': 519, 'VDD_SOC': 1360})
        self.assertEqual(s['temps_c']['gpu'], 47.562)
        self.assertEqual((s['gpu_util'], s['ram_mb']), (0, 844))
        self.assertNotIn('gpu_mhz', s)

    def test_monitor_window_and_main_rail(self):
        monitor = benchmark.Tegrastats()
        monitor.samples = [(t, benchmark.parse_tegrastats(JP6 if t >= 5 else JP5)) for t in range(10)]
        load = monitor.summary(5, 9)
        self.assertEqual((load['main_rail'], load['samples']), ('VDD_IN', 5))
        self.assertAlmostEqual(load['power_w'], 7.52)
        self.assertAlmostEqual(monitor.summary(0, 4)['power_w'], 4.793)
        self.assertEqual(load['temp_max_c']['gpu'], 48.437)
        self.assertIsNone(monitor.summary(20, 30))

    def test_trtexec_summary(self):
        s = benchmark.parse_trtexec(TRTEXEC)
        self.assertEqual(s['throughput_fps'], 512.345)
        self.assertEqual(s['gpu_compute']['median'], 1.71484)
        self.assertEqual(s['gpu_compute']['percentile(99%)'], 1.78711)
        self.assertEqual(s['latency']['mean'], 1.93365)
        self.assertEqual(s['h2d']['median'], 0.109863)

    def test_stats(self):
        s = benchmark.stats([1.0, 2.0, 3.0, 4.0])
        self.assertEqual((s['n'], s['median'], s['min'], s['max']), (4, 2.5, 1.0, 4.0))

class FakeCuda:
    H2D, D2H = 1, 2

    def __init__(self):
        self.buffers = {}

    def malloc(self, size):
        buffer = ctypes.create_string_buffer(size)
        self.buffers[ctypes.addressof(buffer)] = buffer
        return ctypes.addressof(buffer)

    def stream(self):
        return 7

    def copy(self, dst, src, size, kind, stream):
        ctypes.memmove(dst, src, size)

    def sync(self, stream):
        pass

    def free_memory_mb(self):
        return 1000.0, 8000.0

def fake_tensorrt(api_v3):
    trt = types.ModuleType('tensorrt')
    trt.TensorIOMode = types.SimpleNamespace(INPUT='in', OUTPUT='out')
    trt.Logger = type('Logger', (), {'WARNING': 1, '__init__': lambda self, level=None: None})
    trt.nptype = lambda dtype: np.float32
    tensors = [('input', (1, 3, 4, 4), 'in'), ('output', (1, 1, 4, 4), 'out')]

    class Context:
        def __init__(self):
            self.address = {}

        def set_tensor_address(self, name, ptr):
            self.address[name] = ptr

        def _run(self, inp, out):
            x = np.ctypeslib.as_array((ctypes.c_float * 48).from_address(inp)).reshape(1, 3, 4, 4)
            y = np.ctypeslib.as_array((ctypes.c_float * 16).from_address(out)).reshape(1, 1, 4, 4)
            y[:] = x.sum(1, keepdims=True)

        def execute_async_v3(self, stream):
            self._run(self.address['input'], self.address['output'])

        def execute_async_v2(self, bindings, stream_handle):
            self._run(*bindings)

    class Engine:
        device_memory_size = 3 * 2 ** 20
        if api_v3:
            num_io_tensors = 2

            def get_tensor_name(self, i):
                return tensors[i][0]

            def get_tensor_shape(self, name):
                return dict((n, s) for n, s, _ in tensors)[name]

            def get_tensor_dtype(self, name):
                return 'float'

            def get_tensor_mode(self, name):
                return dict((n, m) for n, _, m in tensors)[name]
        else:
            num_bindings = 2

            def get_binding_name(self, i):
                return tensors[i][0]

            def get_binding_shape(self, i):
                return tensors[i][1]

            def get_binding_dtype(self, i):
                return 'float'

            def binding_is_input(self, i):
                return tensors[i][2] == 'in'

        def create_execution_context(self):
            return Context()

    trt.Runtime = type('Runtime', (), {'__init__': lambda self, logger: None,
                                        'deserialize_cuda_engine': lambda self, data: Engine()})
    return trt

class RunnerTest(unittest.TestCase):
    def run_fake(self, api_v3):
        sys.modules['tensorrt'] = fake_tensorrt(api_v3)
        real = benchmark.Cuda
        benchmark.Cuda = FakeCuda
        try:
            with tempfile.NamedTemporaryFile(delete=False) as f:
                f.write(b'engine')
            runner = benchmark.TrtRunner(f.name)
            x = np.random.default_rng(0).standard_normal((1, 3, 4, 4)).astype(np.float32)
            y = runner(x)
            np.testing.assert_allclose(y, x.sum(1, keepdims=True), rtol=1e-6)
            self.assertEqual(runner.activation_mb, 3.0)
            y2 = runner(2 * x)
            np.testing.assert_allclose(y2, 2 * x.sum(1, keepdims=True), rtol=1e-6)
        finally:
            benchmark.Cuda = real
            del sys.modules['tensorrt']
            Path(f.name).unlink()

    def test_tensorrt_8_5_and_later(self):
        self.run_fake(api_v3=True)

    def test_older_tensorrt(self):
        self.run_fake(api_v3=False)

class PipelineTest(unittest.TestCase):
    def test_bilinear_matches_torch(self):
        import torch
        import torch.nn.functional as F
        rng = np.random.default_rng(1)
        for (h, w), (H, W) in [((352, 352), (966, 1225)), ((352, 352), (288, 384)), ((88, 88), (500, 574)),
                               ((352, 352), (352, 352)), ((11, 11), (5, 7))]:
            x = rng.standard_normal((h, w)).astype(np.float32) * 5
            ours = edge_eval.resize_bilinear(x, H, W)
            theirs = F.interpolate(torch.from_numpy(x)[None, None], size=(H, W), mode='bilinear',
                                   align_corners=False)[0, 0].numpy()
            np.testing.assert_allclose(ours, theirs, atol=2e-5)

    def test_preprocessing_matches_torchvision(self):
        from PIL import Image
        from torchvision import transforms
        rng = np.random.default_rng(2)
        image = Image.fromarray(rng.integers(0, 256, (500, 574, 3), dtype=np.uint8))
        theirs = transforms.Compose([transforms.Resize((352, 352)), transforms.ToTensor(),
                                     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])(image)
        np.testing.assert_array_equal(edge_eval.prepare(image)[0], theirs.numpy())

    def test_scores_match_repo_metrics(self):
        repo = Path(__file__).resolve().parents[2] / 'repos' / 'main_5c0'
        if not (repo / 'utils' / 'metrics.py').exists():
            self.skipTest('repo clone not found')
        sys.path.insert(0, str(repo))
        from utils.metrics import dice_score, iou_score, mae_score
        rng = np.random.default_rng(3)
        pred, gt = rng.random((60, 80)), (rng.random((60, 80)) > 0.7).astype(np.float32)
        dice, iou, mae = edge_eval.scores(pred, gt)
        gt_b = (np.clip(gt, 0, 1) > 0.5).astype(np.float64)
        self.assertAlmostEqual(dice, dice_score(pred, gt_b), places=6)
        self.assertAlmostEqual(iou, iou_score(pred, gt_b), places=6)
        self.assertAlmostEqual(mae, mae_score(pred, gt_b), places=6)

class AccuracyCheckTest(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.root = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(4)
        for dataset in edge_eval.TEST_SETS[:1]:
            for folder in ('images', 'masks'):
                (self.root / dataset / folder).mkdir(parents=True)
            for i in range(2):
                Image.fromarray(rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)).save(self.root / dataset / 'images' / f'{i}.png')
                Image.fromarray((rng.random((60, 80)) > 0.6).astype(np.uint8) * 255).save(self.root / dataset / 'masks' / f'{i}.png')

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_compare(self):
        rows = [{'dataset': 'CVC-300', 'image': '0.png', 'dice': 0.80, 'iou': 0.7, 'mae': 0.1},
                {'dataset': 'CVC-300', 'image': '1.png', 'dice': 0.50, 'iou': 0.4, 'mae': 0.2}]
        ref = self.root / 'ref.csv'
        ref.write_text('dataset,image,dice,iou,mae\nCVC-300,0.png,0.795,0.7,0.1\nCVC-300,1.png,0.52,0.4,0.2\n')
        c = benchmark.compare(rows, ref)
        self.assertEqual(c['images'], 2)
        self.assertAlmostEqual(c['mean_dice_change'], (0.005 - 0.02) / 2)
        self.assertAlmostEqual(c['max_abs_dice_change'], 0.02)
        self.assertEqual(c['images_changed_over_0.01'], 1)
        self.assertAlmostEqual(c['reference_table']['CVC-300']['dice'], 0.6575)
        self.assertIsNone(benchmark.compare(rows, self.root / 'missing.csv'))

    def test_logit_check(self):
        rng = np.random.default_rng(5)
        logits = rng.standard_normal((2, 352, 352)).astype(np.float32) * 4
        npz = self.root / 'm_torch_logits.npz'
        np.savez_compressed(npz, names=np.array(['CVC-300/0.png', 'CVC-300/1.png']), logits=logits)
        calls = iter([logits[0] + 0.01, logits[1]])
        runner = lambda x: next(calls)[None, None]
        c = benchmark.logit_check(runner, self.root, npz)
        self.assertEqual(c['images'], 2)
        self.assertAlmostEqual(c['max_abs_logit_diff'], 0.01, places=5)
        self.assertLess(c['max_pixels_flipped'], 0.01)
        self.assertGreater(c['min_mask_dice_vs_torch'], 0.99)

class DemoTest(unittest.TestCase):
    def test_numbered_order_and_outline(self):
        import demo_video
        folder = Path(tempfile.mkdtemp())
        try:
            for name in ('10.png', '2.png', '1.png', 'notes.txt'):
                (folder / name).write_bytes(b'')
            self.assertEqual([p.name for p in demo_video.numbered(folder)], ['1.png', '2.png', '10.png'])
        finally:
            shutil.rmtree(folder)
        mask = np.zeros((20, 20), bool)
        mask[5:15, 5:15] = True
        edge = demo_video.outline(mask)
        self.assertTrue(edge[5, 5] and edge[14, 10] and not edge[10, 10] and not edge[0, 0])

    def test_segment_and_panel(self):
        import demo_video
        frame = np.full((50, 71, 3), 100, np.uint8)
        logits = np.full((1, 1, 352, 352), -5.0, np.float32)
        logits[..., :176, :] = 5.0
        pred, shown, times = demo_video.segment(lambda x: logits, frame)
        self.assertEqual(pred.shape, (50, 71))
        self.assertTrue(pred[:20].all() and not pred[30:].any())
        self.assertEqual(set(times), {'preprocess', 'inference', 'postprocess', 'overlay'})
        self.assertGreater(int(shown[0, 0, 1]), 100)
        both = demo_video.panel(frame, shown, pred, 'test')
        self.assertEqual(both.shape, (50, 142, 3))
        self.assertEqual(tuple(both[25, 71 + 30]), demo_video.RED)

class ProfileTest(unittest.TestCase):
    LAYERS = [
        {'Name': 'Reformatting CopyNode for Input Tensor 0 to {ForeignNode[/model/input_norm/Constant_output_0 + '
                 'ONNXTRT_Broadcast.../model/input_norm/Mul_1]}', 'LayerType': 'Reformat', 'Metadata': ''},
        {'Name': '__myl_MoveSlicSlicMaxSlicMaxGtrCastMul_myl1_0', 'LayerType': 'kgen',
         'Metadata': '[ONNX Layer: /model/input_norm/Mul_1]\x1f[ONNX Layer: /model/input_norm/Greater]'},
        {'Name': '/model/encoder.2/encoder.2.1/a/Conv + /model/encoder.2/encoder.2.1/Relu', 'LayerType': 'CaskConvolution',
         'Metadata': '[ONNX Layer: /model/encoder.2/encoder.2.1/a/Conv]\x1f[ONNX Layer: /model/encoder.2/encoder.2.1/Relu]'},
        {'Name': 'fused', 'LayerType': 'kgen',
         'Metadata': '[ONNX Layer: /model/decoder.0/a/Conv]\x1f[ONNX Layer: /model/heads.0/conv/Conv]'},
        {'Name': '/model/MaxPool_2', 'LayerType': 'CaskPooling', 'Metadata': '[ONNX Layer: /model/MaxPool_2]'},
        {'Name': 'Reformatting CopyNode for Network Input input', 'LayerType': 'NoOp', 'Metadata': ''},
        {'Name': 'Reformatting CopyNode for Input Tensor 0 to {ForeignNode[/model/Relu_4.../model/out4/Conv]}',
         'LayerType': 'Reformat', 'Metadata': ''},
    ]
    PROFILE = [{'count': 100}] + [{'name': l['Name'], 'averageMs': ms, 'medianMs': ms, 'percentage': 0}
                                  for l, ms in zip(LAYERS, (0.1, 0.2, 1.0, 0.4, 0.3, 0.0, 0.2))]

    def test_stages(self):
        import profile_layers as pl
        self.assertEqual(pl.stage_of('/model/encoder.2/encoder.2.1/a/Conv'), 'encoder.2')
        self.assertEqual(pl.stage_of('/model/encoder.2/encoder.2.1/a/Conv', 2), 'encoder.2/encoder.2.1')
        self.assertEqual(pl.stage_of('/model/input_norm/ReduceMax', 2), 'input_norm')
        self.assertEqual(pl.stage_of('/model/Resize_4'), '(forward ops)')
        rows, table, total = pl.summarise(self.LAYERS, self.PROFILE[1:], depth=1)
        got = {t['stage']: round(t['ms'], 6) for t in table}
        self.assertEqual(got, {'input_norm': 0.3, 'encoder.2': 1.0, 'decoder.0': 0.2, 'heads.0': 0.2,
                               '(forward ops)': 0.4, '(input/output copies)': 0.0, 'out4': 0.1})
        self.assertAlmostEqual(total, 2.2)
        self.assertEqual([t['stage'] for t in table][:2], ['input_norm', 'encoder.2'])

    def test_memory_and_compute_from_log(self):
        import profile_layers as pl
        log = ('[01/01/1970-08:12:15] [I] Loaded engine size: 14 MiB\n'
               '[01/01/1970-08:12:15] [I] [TRT] [MemUsageChange] TensorRT-managed allocation in engine deserialization: '
               'CPU +0, GPU +13, now: CPU 0, GPU 16 (MiB)\n'
               '[01/01/1970-08:12:15] [I] [TRT] [MemUsageChange] TensorRT-managed allocation in IExecutionContext '
               'creation: CPU +0, GPU +11, now: CPU 0, GPU 27 (MiB)\n' + TRTEXEC)
        m = pl.memory_from_log(log)
        self.assertEqual((m['trt_managed_gpu_mib'], m['loaded_engine_mib']), (27, 14.0))
        self.assertEqual(pl.compute_from_log(log), 1.71484)

class ReportTest(unittest.TestCase):
    def test_report_from_a_fake_jetson_run(self):
        work = Path(tempfile.mkdtemp())
        try:
            shutil.copy(PACKAGE / 'report.py', work)
            table = {d: {'dice': 0.8, 'iou': 0.7, 'mae': 0.03, 'images': 10} for d in edge_eval.TEST_SETS}
            table['Mean'] = {'dice': 0.8, 'iou': 0.7, 'mae': 0.03, 'images': 50}
            (work / 'manifest.json').write_text(json.dumps({'models': {'m': {
                'display': 'M_x', 'params': 873844, 'onnx_weights': 6985698, 'gmacs_352': 4.85, 'onnx_mb': 26.7}}}))
            (work / 'results' / 'demo').mkdir(parents=True)
            device = json.loads(json.dumps(table))
            device['Mean']['dice'] = 0.79
            result = {'model': 'm', 'precision': 'fp16', 'file_mb': 14.0, 'activation_memory_mb': 9.5,
                      'cuda_free_memory_drop_mb': 30.0,
                      'accuracy': {'table': device, 'non_finite_images': 0, 'end_to_end_fps': 20.0,
                                   'end_to_end_ms': {'mean': 50.0, 'p99': 60.0},
                                   'pipeline_ms': {'preprocess': {'median': 30.0}},
                                   'vs_torch': {'max_abs_dice_change': 0.02, 'images_changed_over_0.01': 3,
                                                'reference_table': table}},
                      'logits_vs_torch': {'max_abs_logit_diff': 0.05, 'max_pixels_flipped': 0.0012},
                      'idle_power': {'power_w': 5.0},
                      'peak_memory_mb': {'peak_increase_mb': 412.0},
                      'trtexec': {'summary': {'throughput_fps': 400.0}, 'compute_ms': {'median': 2.4, 'p99': 2.6},
                                  'latency_ms': {'median': 2.5, 'p99': 2.7},
                                  'power': {'power_w': 9.0, 'temp_max_c': {'gpu': 50.0}}},
                      'energy_mj_per_frame': 22.5}
            (work / 'results' / 'm_fp16.json').write_text(json.dumps(result))
            (work / 'results' / 'logs').mkdir()
            (work / 'results' / 'logs' / 'm_fp16_trtexec.log').write_text(
                '[01/01/1970-09:15:02] [I] [TRT] Loaded engine size: 14 MiB\n'
                '[01/01/1970-09:15:02] [I] [TRT] [MemUsageChange] TensorRT-managed allocation in IExecutionContext '
                'creation: CPU +0, GPU +11, now: CPU 0, GPU 24 (MiB)\n')
            (work / 'results' / 'demo' / 'm_fp16_CVC-ColonDB.json').write_text(json.dumps({
                'model': 'm', 'precision': 'fp16', 'source_name': 'CVC-ColonDB', 'frames': 380, 'width': 574,
                'height': 500, 'pipeline_fps': 40.0, 'ms': {'pipeline': {'mean': 25.0, 'p99': 30.0},
                                                            'inference': {'median': 3.0}},
                'power_w': 8.0, 'video': 'm_fp16_CVC-ColonDB.mp4'}))
            (work / 'results' / 'profile').mkdir()
            (work / 'results' / 'profile' / 'm_fp16.json').write_text(json.dumps({
                'model': 'm', 'precision': 'fp16', 'engine_layers': 62, 'trt_managed_gpu_mib': 27,
                'compute_median_ms_without_profiler': 2.4, 'profiled_total_ms': 3.0,
                'stages': [{'stage': 'input_norm', 'ms': 0.6, 'percent': 20.0},
                           {'stage': 'encoder.2', 'ms': 2.4, 'percent': 80.0}],
                'stages_depth2': [{'stage': 'input_norm', 'ms': 0.6, 'percent': 20.0},
                                  {'stage': 'encoder.2/encoder.2.0', 'ms': 1.5, 'percent': 50.0},
                                  {'stage': 'encoder.2/encoder.2.1', 'ms': 0.6, 'percent': 20.0}]}))
            (work / 'results' / 'profile' / 'm_fp16_profile.json').write_text('[{"count": 1}]')
            import subprocess
            done = subprocess.run([sys.executable, str(work / 'report.py')], capture_output=True, text=True, cwd=work,
                                  encoding='utf-8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
            self.assertEqual(done.returncode, 0, done.stderr)
            md = (work / 'results' / 'edge_summary.md').read_text(encoding='utf-8')
            self.assertIn('| M_x | fp16 | 0.874 | 4.85 | 2.400 (2.600) | 2.500 (2.700) | 400.0 | 50.00 (60.00) | 20.0 | 9.00 | 5.00 | 22.5 | 50.0 |', md)
            self.assertIn('| M_x | fp16 | 0.874 | 6.986 | 14.00 | 26.70 | 24 | 9.5 | 412 |', md)
            self.assertIn('| M_x | fp16 | 0.8000 | 0.7900 | -0.0100 | 0.0200 | 3 | 0.0500 | 0.120 | 0 |', md)
            self.assertIn('| M_x | fp16 | CVC-ColonDB | 380 | 574×500 | 40.0 | 25.00 (30.00) | 3.00 | 8.00 | m_fp16_CVC-ColonDB.mp4 |', md)
            self.assertIn('mDice differs from PyTorch by -0.0100', md)
            self.assertNotIn('-0.0000', md)
            self.assertIn('**Size (MB)**: on-disk size of the serialized TensorRT engine file', md)
            tex = (work / 'results' / 'table_edge.tex').read_text(encoding='utf-8')
            self.assertIn(r'M\_x & 0.874 & 4.85 & 14.0 & 24 & 2.50 (2.70) & 400 & 20.0 & 9.00 & 22.5 & 0.7900 (-0.0100) \\', tex)
            self.assertIn('Size: on-disk size of the serialized TensorRT engine', tex)
            self.assertIn('| M_x | fp16 | 27 | 62 | 2.400 | 3.000 | encoder.2/encoder.2.0 50.0%, input_norm 20.0%, encoder.2/encoder.2.1 20.0% |', md)
            self.assertIn('| encoder.2/(own ops) | 0.3000 | 10.0 |', md)
            self.assertIn('| input_norm | 0.6000 | 20.0 |', md)
            prof = (work / 'results' / 'table_edge_profile.tex').read_text(encoding='utf-8')
            self.assertIn(r'M\_x (27 MiB) & input\_norm & 0.600 & 20.0 \\', prof)
            self.assertIn(r' & encoder.2/encoder.2.0 & 1.500 & 50.0 \\', prof)
            acc = (work / 'results' / 'table_edge_accuracy.tex').read_text(encoding='utf-8')
            self.assertIn(r'M\_x & PyTorch FP32 & 0.8000 & 0.8000 & 0.8000 & 0.8000 & 0.8000 & 0.8000 & -- & -- \\', acc)
            self.assertIn(r' & TensorRT FP16 & 0.8000 & 0.8000 & 0.8000 & 0.8000 & 0.8000 & 0.7900 & -0.0100 & 0.0200 \\', acc)
        finally:
            shutil.rmtree(work)

if __name__ == '__main__':
    unittest.main()
