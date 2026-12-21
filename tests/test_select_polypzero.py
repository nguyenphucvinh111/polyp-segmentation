import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import select_polypzero as sel
import train
from loss import get_loss
from utils.metrics import MetricCalculator


def tiny_dataset(root, count=20):
    """Bright discs on noise; half the names look like ClinicDB, half like Kvasir."""
    rng = np.random.default_rng(0)
    for folder in ('images', 'masks'):
        (Path(root) / 'TrainDataset' / folder).mkdir(parents=True)
    y, x = np.mgrid[:300, :420]
    for i in range(count):
        disc = (x - rng.integers(100, 320)) ** 2 + (y - rng.integers(90, 210)) ** 2 < rng.integers(30, 70) ** 2
        image = (rng.integers(0, 90, (300, 420, 3)) + 120 * disc[..., None]).astype(np.uint8)
        name = f'{i + 1}.png' if i % 2 else f'cju{i:03d}abcdefghijklmnopqrst.png'
        big = (840, 600) if i % 2 == 0 else (420, 300)
        Image.fromarray(image).resize(big).save(Path(root) / 'TrainDataset' / 'images' / name)
        Image.fromarray((disc * 255).astype(np.uint8)).resize(big, Image.NEAREST).save(
            Path(root) / 'TrainDataset' / 'masks' / name)


class SelectionTest(unittest.TestCase):
    def test_recipe_is_the_default_of_train_py(self):
        with mock.patch.object(sys, 'argv', ['train.py', '--model', 'edanet']), \
                mock.patch.object(train, 'train_single_run') as run:
            train.main()
        official = vars(run.call_args.args[0])
        for key, value in vars(sel.recipe('edanet')).items():
            self.assertEqual(official[key], value, key)

    def test_validation_split_is_the_one_of_train_py(self):
        names = [f'{i}.png' for i in range(1450)]
        fit, held = sel.split(names, 'val')
        order = np.random.default_rng(42).permutation(1450).tolist()
        self.assertEqual((fit, held), (order[145:], order[:145]))

    def test_dice_is_the_official_metric(self):
        torch.manual_seed(0)
        logits, masks = torch.randn(11, 1, 40, 40), (torch.rand(11, 1, 40, 40) > .6).float()
        metric = MetricCalculator()
        for p, g in zip(torch.sigmoid(logits).squeeze(1).numpy(), masks.squeeze(1).numpy()):
            metric.update((p - p.min()) / (p.max() - p.min() + 1e-8), g)
        self.assertAlmostEqual(sel.dice(torch.nn.Identity(), logits, masks), metric.get_results()['mDice'], places=6)

    def test_shared_loss_equals_the_official_loss(self):
        shared, official = sel.SharedLoss(), get_loss('structure_loss')
        for seed in range(2):                       # a new batch must not reuse the old weights
            torch.manual_seed(seed)
            mask = F.interpolate((torch.rand(3, 1, 8, 8) > .6).float(), size=256)
            shared.next_batch()
            for size in (256, 352):
                pred, small = torch.randn(3, 1, size, size), F.interpolate(mask, size=size)
                for scale in (1, 3):                # several outputs of the same batch
                    self.assertEqual(shared(pred * scale, small).item(), official(pred * scale, small).item())

    def test_whole_command_writes_the_result(self):
        history = [dict(epoch=e, loss=1., dice=.8 if e > 50 else None) for e in range(1, 101)]
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()) as shown, \
                mock.patch.object(sys, 'argv', ['select_polypzero.py', '--out', f'{root}/out']), \
                mock.patch.object(sel, 'setup_dataset', return_value=root), \
                mock.patch.object(sel, 'run', side_effect=lambda task, arms, *a, **k: {n: history for n in arms}):
            sel.main()
            result = json.loads((Path(root) / 'out' / 'result.json').read_text())
        self.assertIn(f'WINNER: {result["choice"]["winner"]}', shown.getvalue())
        self.assertEqual(set(result['rows']), set(sel.ARMS))

    def test_interrupted_selection_equals_an_uninterrupted_one(self):
        arms = ['edanet', 'polypzero_lk_in']
        if torch.cuda.is_available():       # also a smoke test of the mixed-precision path
            arms += ['polypzero_ind', 'polypzero_bank', 'polypzero_c8_in']
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            tiny_dataset(root)
            with mock.patch.object(sel, 'SAVE', 1):
                whole = sel.run('cross', arms, root, Path(root) / 'a', epochs=2, workers=0)
                sel.run('cross', arms, root, Path(root) / 'b', epochs=2, workers=0, stop_after=1)
                resumed = sel.run('cross', arms, root, Path(root) / 'b', epochs=2, workers=0)
            with Image.open(next((Path(root) / 'TrainDataset_352' / 'images').glob('cju*'))) as small:
                self.assertEqual(min(small.size), 352)
            with self.assertRaises(ValueError):
                sel.run('cross', arms[:1], root, Path(root) / 'b', epochs=2, workers=0)
        for name in arms:
            self.assertEqual([h['epoch'] for h in resumed[name]], [1, 2])
            for a, b in zip(whole[name], resumed[name]):
                if torch.cuda.is_available():       # GPU kernels are not bitwise repeatable
                    self.assertAlmostEqual(a['loss'], b['loss'], delta=.1)
                    self.assertTrue(0 <= b['dice'] <= 1)
                else:
                    self.assertAlmostEqual(a['loss'], b['loss'], places=4)
                    self.assertAlmostEqual(a['dice'], b['dice'], places=3)

    def test_rule_uses_main_effects(self):
        base = dict(ind=.80, lk=.81, bank=.82, c8=.83)
        rows = {f'polypzero_{k}{s}': dict(score=v + (.01 if s else 0)) for k, v in base.items() for s in ('', '_in')}
        self.assertEqual(sel.decide(rows)['winner'], 'polypzero_c8_in')
        rows['polypzero_ind']['score'] = .95      # one lucky number must not decide
        choice = sel.decide(rows)
        self.assertEqual(choice['winner'], 'polypzero_ind')
        self.assertLess(choice['input_norm_gain'], 0)

    def test_summary_averages_the_last_epochs(self):
        history = [dict(epoch=e, loss=1 / e, dice=e / 100 if e > 50 else None) for e in range(1, 101)]
        row = sel.summarise(dict(val=dict(a=history), cross=dict(a=history)))['a']
        self.assertAlmostEqual(row['val'], .955)
        self.assertEqual((row['best'], row['best_epoch']), (1.0, 100))


if __name__ == '__main__':
    unittest.main()
