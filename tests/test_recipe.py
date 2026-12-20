"""All models share one default recipe; the earlier PID recipe is opt-in."""

import sys
import unittest
from unittest import mock

import torch

import train

MODELS = ('polyppid_v2', 'pid_unet', 'pid_unet_v2_hardgate', 'pid_hardgate_ablation_fixed_gains',
          'pranet', 'pidnet_s', 'unet')


def parse(*argv):
    """Arguments exactly as main() hands them to a run."""
    with mock.patch.object(sys, 'argv', ['train.py', *argv]), \
            mock.patch.object(train, 'train_single_run') as run:
        train.main()
    return run.call_args.args[0]


class RecipeTest(unittest.TestCase):
    def check(self, args, optimizer, lr, scheduler):
        built, _ = train.build_optimizer(args, torch.nn.Linear(2, 1))
        self.assertIs(type(built), optimizer)
        self.assertEqual((built.param_groups[0]['lr'], args.scheduler), (lr, scheduler))

    def test_default_is_the_same_for_every_model(self):
        for name in MODELS:
            with self.subTest(name):
                self.check(parse('--model', name), torch.optim.Adam, 1e-4, 'step')

    def test_pid_recipe_is_available_to_every_model(self):
        for name in MODELS:
            with self.subTest(name):
                self.check(parse('--model', name, '--recipe', 'pid'), torch.optim.AdamW, 3e-4, 'cosine')

    def test_explicit_flags_win(self):
        args = parse('--model', 'pid_unet', '--lr', '0.0002', '--scheduler', 'cosine')
        self.check(args, torch.optim.Adam, 2e-4, 'cosine')


if __name__ == '__main__':
    unittest.main()
