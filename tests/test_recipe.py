import sys
import unittest
from unittest import mock

import torch

import train

MODELS = ('polyporient', 'polyporient_abl_no_rr', 'edanet_eq', 'pranet', 'unet', 'dhrnet')

def parse(*argv):
    with mock.patch.object(sys, 'argv', ['train.py', *argv]), \
            mock.patch.object(train, 'train_single_run') as run:
        train.main()
    return run.call_args.args[0]

class RecipeTest(unittest.TestCase):
    def test_default_is_the_same_for_every_model(self):
        for name in MODELS:
            with self.subTest(name):
                args = parse('--model', name)
                built, _ = train.build_optimizer(args, torch.nn.Linear(2, 1))
                self.assertIs(type(built), torch.optim.Adam)
                self.assertEqual(built.param_groups[0]['lr'], 1e-4)
                self.assertEqual((args.epochs, args.batchsize, args.trainsize, args.clip, args.decay_rate,
                                  args.decay_epoch, args.seed, args.loss), (100, 8, 352, .5, .1, 50, 42, 'structure_loss'))

    def test_explicit_flags_win(self):
        args = parse('--model', 'polyporient', '--lr', '0.0002')
        built, _ = train.build_optimizer(args, torch.nn.Linear(2, 1))
        self.assertEqual(built.param_groups[0]['lr'], 2e-4)

if __name__ == '__main__':
    unittest.main()
