import contextlib
import csv
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

from models import get_model, list_models

list_models()    # fill the registry before one model file is imported on its own

from experiments import polypzero_ablation as study
from models.polypzero import OrientedConv, PolypZero, orientation_tables
from models.polypzero_ablation import (ABLATIONS, FACTORIAL, FULL, MATCHED_IND, PolypZeroAblation, RingConv,
                                       config, named_kernels, ring_tables)
from tests.test_polypzero import settle
from utils.checkpoint import Checkpointer
from utils.evaluator import Evaluator
from utils.metrics import MetricCalculator


def built(make, seed=0):
    """A model built from a known generator state, and the state it leaves behind."""
    torch.manual_seed(seed)
    model = make()
    return model, torch.get_rng_state()


def size(model):
    return sum(p.numel() for p in model.parameters())


class VariantTest(unittest.TestCase):
    def test_full_and_no_fov_are_the_trained_models(self):
        for variant, input_norm in (('full', True), ('no_fov', False)):     # polypzero_c8_in, polypzero_c8
            with self.subTest(variant):
                ours, our_state = built(lambda: PolypZeroAblation(variant))
                theirs, their_state = built(lambda: PolypZero('c8', input_norm=input_norm))
                self.assertEqual(list(ours.state_dict()), list(theirs.state_dict()))
                for key, value in theirs.state_dict().items():
                    self.assertTrue(torch.equal(ours.state_dict()[key], value), key)
                self.assertTrue(torch.equal(our_state, their_state))
                x = torch.randn(2, 3, 96, 96)
                for a, b in zip(ours.train()(x), theirs.train()(x)):
                    self.assertTrue(torch.equal(a, b))
                self.assertTrue(torch.equal(ours.eval()(x), theirs.eval()(x)))

    def test_every_variant_leaves_the_generator_where_the_full_model_does(self):
        _, expected = built(lambda: PolypZero('c8', input_norm=True), seed=3)
        for name in ABLATIONS:
            with self.subTest(name):
                _, state = built(lambda: get_model(f'polypzero_abl_{name}'), seed=3)
                self.assertTrue(torch.equal(state, expected))

    def test_variants_with_the_full_shapes_start_from_its_weights(self):
        reference = built(lambda: PolypZeroAblation('full'))[0].state_dict()
        for name in ('no_fov', 'global_std', 'gain_1', 'no_ds'):
            with self.subTest(name):
                weights = built(lambda: PolypZeroAblation(name))[0].state_dict()
                self.assertEqual(len(weights), len(reference) - (6 if name == 'no_ds' else 0))
                for key, value in weights.items():
                    self.assertTrue(torch.equal(value, reference[key]), key)

    def test_sigma_variants_rescale_the_full_draw(self):
        full = built(lambda: PolypZeroAblation('full'))[0]
        reference, kernels = full.state_dict(), {key for key, _, _ in named_kernels(full)}
        for name, sigma in (('sigma_1e-3', 1e-3), ('sigma_1e-2', 1e-2)):
            with self.subTest(name):
                for key, value in built(lambda: PolypZeroAblation(name))[0].state_dict().items():
                    expected = reference[key] * (sigma / FULL['sigma']) if key in kernels else reference[key]
                    self.assertTrue(torch.allclose(value, expected, rtol=1e-6, atol=0), key)

    def test_default_initialisation_is_that_of_the_equivalent_convolution(self):
        fans = {key: fan for key, _, fan in named_kernels(PolypZeroAblation('no_aci'))}
        self.assertEqual(fans['stem.0.weight'], 3 * 9)                # lifting layer: RGB x 3 x 3
        self.assertEqual(fans['stem.1.weight'], 32 * 9)               # 4 features x 8 orientations x 3 x 3
        self.assertEqual(fans['heads.0.conv.weight'], 64)             # 8 features x 8 tied orientations
        self.assertEqual(fans['project.0.weight'], 128)               # 1 x 1 over 128 channels
        for name in ('no_aci', 'plain'):
            model = PolypZeroAblation(name)
            with self.subTest(name):
                for key, weight, fan in named_kernels(model):
                    bound = fan ** -.5
                    self.assertLessEqual(weight.abs().max().item(), bound, key)
                    if weight.numel() >= 2000:
                        self.assertAlmostEqual(weight.std().item() * (3 * fan) ** .5, 1, delta=.1, msg=key)
                self.assertEqual([head.gain for head in model.heads], [1.0] * 4)
        for name in ('full', 'no_rr', 'c4'):
            self.assertEqual({head.gain for head in PolypZeroAblation(name).heads}, {10.0})

    def test_parameter_budget(self):
        full = size(PolypZero('c8', input_norm=True))
        for name in ABLATIONS:
            with self.subTest(name):
                count = size(PolypZeroAblation(name))
                if name == 'no_rr_wide':
                    self.assertEqual(count, 6_990_724)                # the full widths, 8x the parameters
                else:
                    self.assertLess(count, 1_000_000)
                    self.assertLess(abs(count / full - 1), .02)

    def test_factorial_cells_switch_only_the_three_components(self):
        self.assertEqual(sorted(FACTORIAL.values()), sorted(itertools.product((0, 1), repeat=3)))
        for name, (rr, aci, fov) in FACTORIAL.items():
            cfg = config(name)
            with self.subTest(name):
                self.assertEqual((cfg['conv'], cfg['widths'], cfg['stem']),
                                 (FULL['conv'], FULL['widths'], FULL['stem']) if rr else
                                 (MATCHED_IND['conv'], MATCHED_IND['widths'], MATCHED_IND['stem']))
                self.assertEqual((cfg['init'], cfg['gain']), (FULL['init'], FULL['gain']) if aci else ('default', 1.0))
                self.assertEqual(cfg['image_norm'], 'fov' if fov else 'none')
                rest = set(FULL) - {'conv', 'widths', 'stem', 'init', 'gain', 'image_norm'}
                self.assertEqual({k: cfg[k] for k in rest}, {k: FULL[k] for k in rest})

    def test_ring_tables(self):
        for a, b in zip(ring_tables(8), orientation_tables()):
            self.assertTrue(torch.equal(a, b))
        torch.manual_seed(0)
        oriented, ring = OrientedConv(16, 32), RingConv(16, 32, turns=8)
        ring.weight.data.copy_(oriented.weight.data)
        self.assertTrue(torch.equal(oriented.kernel(), ring.kernel()))
        relative, position = ring_tables(4)
        for a in range(4):
            for b in range(4):
                self.assertTrue(torch.equal(position[a][position[b]], position[(a + b) % 4]))
                self.assertEqual((a + relative[a, b].item()) % 4, b)
        kernel = RingConv(3, 8, lift=True).kernel().reshape(2, 4, 3, 3, 3)
        for turn in range(4):                                        # each turn is an exact quarter turn
            self.assertTrue(torch.equal(kernel[:, turn], kernel[:, 0].rot90(turn, (-2, -1))))

    def test_rotation_invariance_comes_from_ring_rotation(self):
        x = torch.randn(1, 3, 128, 128)
        for name, invariant in (('full', True), ('c4', True), ('rr_only', True), ('no_rr', False)):
            model = settle(PolypZeroAblation(name))
            with torch.no_grad(), self.subTest(name):
                straight = model(x)
                error = max((model(x.rot90(k, (-2, -1))) - straight.rot90(k, (-2, -1))).abs().max().item()
                            for k in (1, 2, 3)) / straight.std().item()
                (self.assertLess if invariant else self.assertGreater)(error, 1e-3 if invariant else 1e-1)

    def test_outputs_and_gradients(self):
        for name in ABLATIONS:
            model = PolypZeroAblation(name).train()
            with self.subTest(name):
                outputs = model(torch.randn(2, 3, 64, 64))
                outputs = outputs if isinstance(outputs, list) else [outputs]
                self.assertEqual(len(outputs), 1 if name == 'no_ds' else 4)
                self.assertTrue(all(o.shape == (2, 1, 64, 64) for o in outputs))
                sum(o.square().mean() for o in outputs).backward()
                for key, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, key)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), key)
                self.assertEqual(model.eval()(torch.randn(1, 3, 64, 64)).shape, (1, 1, 64, 64))
        for name in ('c4', 'no_rr'):
            model = PolypZeroAblation(name).train()
            for side in (256, 352, 448):
                with self.subTest(name, side=side):
                    self.assertEqual(model(torch.randn(1, 3, side, side))[-1].shape, (1, 1, side, side))

    def test_profiler_counts_ring_convolutions(self):
        import thop
        for name in ('c4', 'no_rr', 'full'):
            with self.subTest(name):
                model, x = PolypZeroAblation(name).eval(), torch.randn(1, 3, 128, 128)
                with torch.no_grad(), FlopCounterMode(display=False) as counter:
                    model(x)
                macs, _ = thop.profile(model, inputs=(x,), custom_ops=model.profiling_custom_ops(), verbose=False)
                self.assertAlmostEqual(macs / (counter.get_total_flops() / 2), 1, delta=.05)


def write_image_folder(root, names, side=(40, 48), seed=0):
    rng = np.random.default_rng(seed)
    for part in ('images', 'masks'):
        (root / part).mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.fromarray(rng.integers(0, 255, (*side, 3), dtype=np.uint8)).save(root / 'images' / name)
        mask = np.zeros(side, np.uint8)
        mask[8:30, 10:20 + rng.integers(0, 20)] = 255
        Image.fromarray(mask).save(root / 'masks' / name)


def write_run(out, variant, seed, dice_by_dataset, model=None, lr=1e-4, validation=('v1.png', 'v2.png')):
    """A finished run as train.py leaves it: metrics.csv, config, train log; and per_image.csv."""
    run = study.run_name(variant, seed)
    results = out / 'results' / run
    results.mkdir(parents=True)
    with (results / 'per_image.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('dataset', 'image', 'dice', 'iou'))
        for dataset, values in dice_by_dataset.items():
            writer.writerows((dataset, f'{i}.png', v, .9 * v) for i, v in enumerate(values))
    with (results / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('', 'mDice', 'mIoU'))
        means = {d: float(np.mean(v)) for d, v in dice_by_dataset.items()}
        writer.writerows((d, m, .9 * m) for d, m in means.items())
        writer.writerow(('Mean', np.mean(list(means.values())), .9 * np.mean(list(means.values()))))
    settings = dict(model=model or study.model_name(variant), seed=seed, seeds=[str(seed)], lr=lr, epochs=100,
                    batchsize=8, run_name=run, output_root=str(out))
    (out / 'logs' / run).mkdir(parents=True)
    (out / 'logs' / f'{run}_config.json').write_text(json.dumps(
        {'config': settings, 'train': ['/a/t1.png', '/a/t2.png'], 'validation': [f'/a/{v}' for v in validation]}))
    with (out / 'logs' / run / 'train_log.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('epoch', 'mDice'))
        writer.writerows((epoch, .8 + epoch / 1000) for epoch in range(1, 101))


def write_notebook(path, model, seed, best_epoch, best_value, lr='0.0001'):
    """A notebook that ran train.py once, with the lines train.py prints."""
    lines = [f'Model: {model} | Loss: structure_loss | Seed: {seed} | Device: cuda',
             'Resolution: 352x352 (Stochastic Multi-scale [0.75, 1.0, 1.25] (Fast))',
             'Recipe: baseline | Scheduler: step', f'LR: {lr} | Epochs: 100 | Batch: 8',
             '[Data] Copy-paste probability: 0.35', '[Data] Training pairs: 1305 | Validation pairs: 145']
    for epoch in range(1, 101):
        value = best_value if epoch == best_epoch else best_value - .01
        lines.append(f'[Epoch {epoch:03d}] Train Loss: 1.0000 | Val mDice: {value:.4f} | Val mIoU: 0.8000 | Val MAE: 0.0300')
        if epoch in (1, best_epoch):
            lines.append(f"[Checkpointer] New best model at epoch {epoch} with mDice={value:.4f} -> Saved to 'x'.")
    table = dict(zip(study.TEST_SETS, (.85, .9, .78, .73, .9)))
    table['Mean'] = float(np.mean(list(table.values())))
    lines += ['+---+', '|                   |   mDice |   mIoU |',
              *[f'| {name:17s} |  {value:.4f} | {value - .1:.4f} |' for name, value in table.items()]]
    output = {'output_type': 'stream', 'name': 'stdout', 'text': [line + '\n' for line in lines]}
    progress = {'output_type': 'stream', 'name': 'stderr', 'text': ['Epoch [001/100]: 50%\r']}
    path.write_text(json.dumps({'cells': [{'cell_type': 'code', 'source': '!python train.py',
                                           'outputs': [progress, output]}]}))
    return table


def write_checkpoint(path, model, epoch, value):
    with contextlib.redirect_stdout(io.StringIO()):
        Checkpointer(save_dir=str(path.parent), model_name='x', save_periodic=False).save(model, None, epoch, {'mDice': value})
    (path.parent / 'x' / 'best.pth').replace(path)


class StudyTest(unittest.TestCase):
    def test_phases_cover_every_variant_once(self):
        self.assertEqual(sorted(study.VARIANTS), sorted(set(ABLATIONS) - {'full'}))
        self.assertEqual(len(study.VARIANTS), len(set(study.VARIANTS)))
        self.assertEqual(set(study.LABELS), set(ABLATIONS))
        self.assertEqual(study.TEST_SETS, tuple(Evaluator.TEST_SETS))
        for variant in ['full', *study.VARIANTS]:
            self.assertIn(study.model_name(variant), list_models())

    def test_training_uses_the_baseline_command(self):
        self.assertEqual(study.train_command('no_rr', 42, '/out', python='python'),
                         ['python', 'train.py', '--model', 'polypzero_abl_no_rr', '--seeds', '42', '--no_periodic',
                          '--run_name', 'pzabl_no_rr_seed42', '--output_root', '/out'])
        self.assertEqual(study.train_command('no_rr', 42, '/out', 'last.pth')[-2:], ['--resume', 'last.pth'])
        self.assertEqual(study.run_name('full', 3407), 'polypzero_c8_in_seed3407')
        self.assertEqual(study.plan(['A', 'B'], [42, 3407])[:4],
                         [('no_rr', 42), ('no_aci', 42), ('no_fov', 42), ('no_rr', 3407)])
        self.assertEqual(study.plan(['A'], [42], ['no_fov']), [('no_fov', 42)])
        with self.assertRaises(ValueError):
            study.plan(['A'], [42], ['unknown'])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            study.main(['train', '--output_root', '/out'])           # training needs explicit phases

    def test_runs_are_skipped_resumed_or_started(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'results' / 'pzabl_no_rr_seed42').mkdir(parents=True)
            (out / 'results' / 'pzabl_no_rr_seed42' / 'metrics.csv').write_text('done')
            snapshots = out / 'snapshots' / 'pzabl_no_aci_seed42'
            snapshots.mkdir(parents=True)
            (snapshots / 'best.pth').write_text('saved')
            log = out / 'logs' / 'pzabl_no_fov_seed42' / 'train_log.csv'
            log.parent.mkdir(parents=True)
            log.write_text('epoch,mDice\n')
            self.assertEqual(study.run_state(out, 'pzabl_no_rr_seed42'), ('done', None))
            self.assertEqual(study.run_state(out, 'pzabl_no_aci_seed42'), ('resume', snapshots / 'best.pth'))
            (snapshots / 'last.pth').write_text('saved')
            self.assertEqual(study.run_state(out, 'pzabl_no_aci_seed42'), ('resume', snapshots / 'last.pth'))
            self.assertEqual(study.run_state(out, 'pzabl_no_fov_seed42'), ('new', None))

            with contextlib.redirect_stdout(io.StringIO()):
                study.train(out, ['A'], [42], dry_run=True)
            self.assertTrue(log.is_file())                           # a dry run changes nothing

            calls = []

            def finish(command, cwd, check):
                calls.append(command)
                run = command[command.index('--run_name') + 1]
                (out / 'results' / run).mkdir(parents=True, exist_ok=True)
                (out / 'results' / run / 'metrics.csv').write_text('done')

            with mock.patch.object(study.subprocess, 'run', finish), mock.patch.object(study, 'commit', lambda: 'abc'), \
                    contextlib.redirect_stdout(io.StringIO()):
                study.train(out, ['A'], [42])
            self.assertEqual([c[c.index('--run_name') + 1] for c in calls], ['pzabl_no_aci_seed42', 'pzabl_no_fov_seed42'])
            self.assertEqual(calls[0][-2:], ['--resume', str(snapshots / 'last.pth')])
            self.assertNotIn('--resume', calls[1])
            self.assertFalse(log.exists())                           # the empty log was set aside, not deleted
            self.assertEqual(len(list(log.parent.glob('train_log.stale-*.csv'))), 1)
            records = [json.loads(line) for line in (out / 'logs' / 'polypzero_ablation_runs.jsonl').open()]
            self.assertEqual([(r['run'], r['commit']) for r in records],
                             [('pzabl_no_aci_seed42', 'abc'), ('pzabl_no_fov_seed42', 'abc')])

    def test_adopting_runs_trained_with_the_baseline_notebook(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, inbox = Path(tmp) / 'out', Path(tmp) / 'inbox'
            inbox.mkdir()
            table = write_notebook(inbox / 'a.ipynb', 'polypzero_abl_no_rr', 42, 7, .9123)
            write_checkpoint(inbox / 'a.pth', get_model('polypzero_abl_no_rr'), 7, .9123)
            with contextlib.redirect_stdout(io.StringIO()):
                record = study.adopt(out, inbox / 'a.pth', inbox / 'a.ipynb')
                study.adopt(out, inbox / 'a.pth', inbox / 'a.ipynb')            # adopting twice changes nothing
            run = 'pzabl_no_rr_seed42'
            self.assertEqual(record['run'], run)
            self.assertTrue((out / 'snapshots' / run / 'best.pth').is_file())
            metrics = study.read_metrics(out / 'results' / run / 'metrics.csv')
            self.assertEqual({d: metrics[d]['mDice'] for d in table}, {d: round(v, 4) for d, v in table.items()})
            runs = study.collect(out, [42], ['no_rr'])
            self.assertEqual(runs['no_rr', 42]['validation'], (.9123, 7, 100))
            problems, notes = study.audit(runs)
            self.assertEqual(problems, [])
            self.assertEqual(len(notes), 1)
            self.assertIn('a.ipynb', notes[0])

            write_checkpoint(inbox / 'other.pth', settle(get_model('polypzero_abl_no_rr'), size=64), 7, .9123)
            with self.assertRaises(FileExistsError):                          # never overwrite another run
                study.adopt(out, inbox / 'other.pth', inbox / 'a.ipynb')

            write_notebook(inbox / 'b.ipynb', 'polypzero_abl_no_rr', 3407, 9, .9, lr='0.001')
            write_checkpoint(inbox / 'b.pth', get_model('polypzero_abl_no_rr'), 9, .9)
            with self.assertRaisesRegex(ValueError, 'lr is 0.001'):
                study.adopt(out, inbox / 'b.pth', inbox / 'b.ipynb')

            write_notebook(inbox / 'c.ipynb', 'polypzero_c8_in', 42, 5, .9)  # the weights of polypzero_abl_no_fov
            write_checkpoint(inbox / 'c.pth', get_model('polypzero_abl_no_fov'), 5, .9)
            with self.assertRaisesRegex(ValueError, 'architecture'):
                study.adopt(out, inbox / 'c.pth', inbox / 'c.ipynb')

            write_notebook(inbox / 'd.ipynb', 'polypzero_abl_no_rr', 1234, 8, .91)
            write_checkpoint(inbox / 'd.pth', get_model('polypzero_abl_no_rr'), 8, .91)
            (inbox / 'lonely.pth').write_bytes((inbox / 'd.pth').read_bytes())
            for name in ('b', 'c', 'other'):
                (inbox / f'{name}.pth').unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                records, failures = study.adopt_folder(out, inbox)
            self.assertEqual(sorted(r['run'] for r in records), ['pzabl_no_rr_seed1234', 'pzabl_no_rr_seed42'])
            self.assertEqual(len(failures), 1)
            self.assertIn('lonely.pth', failures[0])

    def test_per_image_scores_reproduce_the_metric_calculator(self):
        rng = np.random.default_rng(0)
        reference, ours = MetricCalculator(), study.PerImage()
        for _ in range(4):
            gt = (rng.random((40, 50)) > .6).astype(np.float32)
            pred = np.clip(gt * .7 + rng.random((40, 50)) * .5, 0, 1)
            reference.update(pred, gt)
            ours.update(pred, gt)
        expected, got = reference.get_results(), ours.get_results()
        self.assertAlmostEqual(expected['mDice'], got['mDice'], places=12)
        self.assertAlmostEqual(expected['mIoU'], got['mIoU'], places=12)
        self.assertEqual(len(ours.finished[0][0]), 4)

    def test_scoring_reproduces_the_evaluator_and_refuses_a_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / 'data', Path(tmp) / 'out'
            for index, dataset in enumerate(study.TEST_SETS):
                write_image_folder(root / 'TestDataset' / dataset, ['a.png', 'b.png'], seed=index)
            run = study.run_name('no_rr', 42)
            model = settle(get_model('polypzero_abl_no_rr'), size=64)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                Checkpointer(save_dir=str(out / 'snapshots'), model_name=run, save_periodic=False).save(
                    model, None, 1, {'mDice': .5})
                evaluator = Evaluator(data_root=str(root), model=model, device=torch.device('cpu'))
                evaluator.save_csv(evaluator.evaluate_all(), path=str(out / 'results' / run / 'metrics.csv'))
                gap = study.score_run(out, 'no_rr', 42, root, torch.device('cpu'))
            self.assertLess(gap, 1e-9)
            scores = study.read_per_image(out / 'results' / run / 'per_image.csv')
            self.assertEqual(sorted(scores), sorted((d, n) for d in study.TEST_SETS for n in ('a.png', 'b.png')))

            metrics = (out / 'results' / run / 'metrics.csv').read_text()
            first = metrics.splitlines()[1].split(',')
            first[1] = str(float(first[1]) + .01)
            (out / 'results' / run / 'metrics.csv').write_text(metrics.replace(metrics.splitlines()[1], ','.join(first)))
            (out / 'results' / run / 'per_image.csv').unlink()
            with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                study.score_run(out, 'no_rr', 42, root, torch.device('cpu'))
            self.assertFalse((out / 'results' / run / 'per_image.csv').exists())

    def test_statistics(self):
        np.testing.assert_allclose(study.holm([.01, .04, .03]), [.03, .06, .06])
        zero = {d: np.zeros(20) for d in study.TEST_SETS}
        self.assertEqual(study.paired_tests(zero, rounds=500), (0.0, 0.0, 0.0, 1.0))
        rng = np.random.default_rng(0)
        worse = {d: rng.normal(-.05, .02, 30) for d in study.TEST_SETS}
        delta, low, high, p = study.paired_tests(worse, rounds=2000)
        self.assertLess(high, 0)
        self.assertLess(low, delta)
        self.assertAlmostEqual(p, 1 / 2001)
        self.assertAlmostEqual(study.lr_squared_steps(100), 163 * (49e-8 + 50e-10 + 1e-12))

    def test_report_tables_tests_and_checks(self):
        rng = np.random.default_rng(1)
        counts = dict(zip(study.TEST_SETS, (6, 7, 8, 9, 10)))
        base = {d: rng.uniform(.5, .9, n) for d, n in counts.items()}

        def dice(shift):
            return {d: np.clip(v + shift + rng.normal(0, .01, len(v)), 0, 1) for d, v in base.items()}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for seed in study.SEEDS:
                write_run(out, 'full', seed, dice(0))
                write_run(out, 'no_rr', seed, dice(-.05))
                write_run(out, 'no_fov', seed, dice(.0))
            with contextlib.redirect_stdout(io.StringIO()):
                rows, effects, problems = study.report(out, study.SEEDS, ['no_rr', 'no_fov'], rounds=2000)
            self.assertEqual(problems, [])
            self.assertEqual(effects, [])
            row = {r['variant']: r for r in rows}
            self.assertEqual([r['variant'] for r in rows], ['full', 'no_rr', 'no_fov'])
            self.assertEqual(row['full']['n'], 3)
            self.assertAlmostEqual(row['no_rr']['dMean'], -.05, delta=.01)
            self.assertEqual(row['no_rr']['worse seeds'], '3/3')
            self.assertLess(row['no_rr']['CI high'], 0)
            self.assertLess(row['no_rr']['p Holm'], .05)
            self.assertGreater(row['no_fov']['CI high'], row['no_fov']['dImage'])
            self.assertAlmostEqual(row['no_rr']['Val'], .9)
            folder = out / 'polypzero_ablation'
            table = (folder / 'table.tex').read_text()
            self.assertIn('PolypZero (full)', table)
            self.assertIn(r'$^{\dagger}$', table)
            for name in ('summary.csv', 'runs.csv', 'summary.md'):
                self.assertTrue((folder / name).is_file())

        with tempfile.TemporaryDirectory() as tmp:                    # unfair runs are reported
            out = Path(tmp)
            write_run(out, 'full', 42, dice(0))
            write_run(out, 'no_rr', 42, dice(0), lr=1e-3)
            write_run(out, 'no_aci', 42, dice(0), validation=('v1.png', 'v3.png'))
            write_run(out, 'no_fov', 42, dice(0), model='polypzero_c8')
            runs = study.collect(out, [42], ['full', 'no_rr', 'no_aci', 'no_fov'])
            problems, notes = study.audit(runs)
            self.assertEqual(notes, [])
            self.assertTrue(any('pzabl_no_rr_seed42: lr=0.001' in p for p in problems), problems)
            self.assertTrue(any('pzabl_no_aci_seed42: its validation images' in p for p in problems), problems)
            self.assertTrue(any('pzabl_no_fov_seed42: trained polypzero_c8' in p for p in problems), problems)

    def test_factorial_effects(self):
        coefficients = np.array([.05, .02, .01])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for cell, levels in FACTORIAL.items():
                for seed in (42, 3407):
                    value = .6 + coefficients @ np.array(levels) + (.001 if seed == 42 else -.001)
                    write_run(out, cell, seed, {d: np.full(4, value) for d in study.TEST_SETS})
            runs = study.collect(out, [42, 3407], list(FACTORIAL))
        effects = {e['effect']: e['mean'] for e in study.factorial_effects(runs, [42, 3407])}
        self.assertAlmostEqual(effects['RR-Conv'], .05)
        self.assertAlmostEqual(effects['ACI'], .02)
        self.assertAlmostEqual(effects['FoV-Std'], .01)
        for name in ('RR-Conv x ACI', 'RR-Conv x FoV-Std', 'ACI x FoV-Std', 'RR-Conv x ACI x FoV-Std'):
            self.assertAlmostEqual(effects[name], 0)

    def test_motion_reconstructs_the_initial_weights(self):
        import train
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run = study.run_name('no_aci', 42)
            train.set_seed(42)
            model = get_model('polypzero_abl_no_aci')                # untrained: every kernel is still its start
            with contextlib.redirect_stdout(io.StringIO()):
                Checkpointer(save_dir=str(out / 'snapshots'), model_name=run, save_periodic=False).save(
                    model, None, 100, {'mDice': .5})
                rows = study.motion(out, [42], ['no_aci'])
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0]['cosine'], 1, places=6)
            self.assertLess(rows[0]['formula'], 1)

    def test_views_of_an_invariant_model(self):
        x = torch.zeros(1, 1, 64, 64)
        x[..., 20:40, 24:36] = 1
        blurred = torch.nn.functional.avg_pool2d(x, 9, 1, 4)
        self.assertTrue(torch.allclose(study.rotate(blurred, 90), blurred.rot90(1, (-2, -1)), atol=1e-6))
        back = study.rotate(study.rotate(blurred, 30), -30)
        self.assertLess((back - blurred).abs().max().item(), .05)
        self.assertEqual(study.frame(torch.ones(1, 3, 8, 8), 2)[0, 0].sum().item(), 16)
        with tempfile.TemporaryDirectory() as tmp:
            out, root = Path(tmp) / 'out', Path(tmp) / 'data'
            write_image_folder(root / 'TrainDataset', ['a.png', 'b.png', 'c.png'])
            run = study.run_name('full', 42)
            with contextlib.redirect_stdout(io.StringIO()):
                Checkpointer(save_dir=str(out / 'snapshots'), model_name=run, save_periodic=False).save(
                    settle(get_model('polypzero_c8_in'), size=64), None, 1, {'mDice': .5})
                rows = study.views(out, root, [42], ['full'])
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0]['turn 90/180/270 agreement'], .999)


if __name__ == '__main__':
    unittest.main()
