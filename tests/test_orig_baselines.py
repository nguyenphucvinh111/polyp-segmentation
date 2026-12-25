"""The baselines rebuilt from their official code or paper (``*_orig``, ``mkunet``, ``tinyunet``, ``dhrnet``).

Each one is checked against the numbers its paper prints, and against the conventions of
the trainer: one logit map at input size in evaluation, and in training, a list whose
last element is that map.
"""

import unittest
from unittest import mock

import torch
from torch.utils.flop_counter import FlopCounterMode

from models import get_model, list_models

list_models()    # fills the registry only if no other test module has registered a model yet

# Import every file under test, so that its names are registered whatever ran before.
import models.egeunet_orig  # noqa: E402,F401
import models.espnetv2_orig  # noqa: E402,F401
from models.edanet_orig import EDANetOrig  # noqa: E402
from models.enet_orig import ENetOrig  # noqa: E402
from models.nanonet_orig import NanoNetOrig  # noqa: E402
from models.pidnet_s_orig import PIDNetSOrig  # noqa: E402
from models.mkunet import MK_UNet, CHANNELS as MK_CHANNELS  # noqa: E402
from models.tinyunet import TinyUNet  # noqa: E402
from models.dhrnet import DHRNet  # noqa: E402

try:
    import thop    # the counter the official MK-UNet and TinyU-Net scripts use
except ImportError:    # pragma: no cover
    thop = None

# name: (trainable parameters with one class, outputs in training)
ORIGINALS = {
    'edanet_orig': (678_580, 1),
    'enet_orig': (363_141, 1),
    'pidnet_s_orig': (7_697_634, 2),
    'espnetv2_orig': (508_958, 2),
    'nanonet_orig': (230_737, 1),
    'nanonet_b_orig': (128_321, 1),
    'nanonet_c_orig': (34_073, 1),
    'egeunet_orig': (53_374, 6),
    'mkunet': (315_566, 1),
    'tinyunet': (481_105, 1),
    'dhrnet': (65_156, 1),
}

# Parameters that the official code creates but never uses; they are kept so that the
# parameter count and the state dict match the official network.
UNUSED = {
    # A strided EESP with down_method='avg' returns before its PReLU (segmentation/cnn/Model.py).
    'espnetv2_orig': ['net.level2_0.eesp.module_act.weight', 'net.level3_0.eesp.module_act.weight',
                      'net.level4_0.eesp.module_act.weight'],
    # The side heads are run but their maps are not returned (``return [p4]  #[p4, p3, p2, p1]``).
    'mkunet': ['out1.weight', 'out1.bias', 'out2.weight', 'out2.bias', 'out3.weight', 'out3.bias'],
}


def count(model):
    return sum(p.numel() for p in model.parameters())


def gmac(model, h, w):
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model.eval()(torch.zeros(1, 3, h, w))
    return counter.get_total_flops() / 2e9


class PaperNumbersTest(unittest.TestCase):
    def test_parameter_counts_are_pinned(self):
        for name, (params, _) in ORIGINALS.items():
            with self.subTest(name):
                self.assertEqual(count(get_model(name)), params)

    def test_nanonet_matches_table_ii_exactly(self):
        # Keras counts BatchNorm moving statistics; the paper's Table II does the same.
        for variant, paper in (('A', 235_425), ('B', 132_049), ('C', 36_561)):
            with self.subTest(variant):
                self.assertEqual(NanoNetOrig(variant).keras_parameter_count(), paper)

    def test_counts_round_to_the_published_ones(self):
        self.assertEqual(round(count(get_model('egeunet_orig')) / 1e6, 3), 0.053)
        self.assertEqual(round(count(PIDNetSOrig(19, aux_head=False)) / 1e6, 1), 7.6)
        self.assertAlmostEqual(count(EDANetOrig(19)) / 1e6, 0.68, delta=0.01)
        self.assertAlmostEqual(count(ENetOrig(19)) / 1e6, 0.37, delta=0.01)

    def test_mkunet_widths_round_to_the_published_ones(self):
        for key, paper in (('T', 0.027), ('S', 0.093), ('base', 0.316), ('M', 1.15), ('L', 3.76)):
            with self.subTest(key):
                digits = 2 if paper >= 1 else 3
                self.assertEqual(round(count(MK_UNet(1, 3, channels=MK_CHANNELS[key])) / 1e6, digits), paper)

    def test_tinyunet_matches_the_paper(self):
        # The paper's ISIC2018 network has two classes: 0.48M parameters and 3.33 GFLOPs at 256x256.
        model = TinyUNet(num_classes=2)
        self.assertEqual(round(count(model) / 1e6, 2), 0.48)
        if thop is not None:
            macs = thop.profile(model.eval(), inputs=(torch.zeros(1, 3, 256, 256),), verbose=False)[0]
            self.assertEqual(round(2 * macs / 1e9, 2), 3.33)    # the official script reports 2 x MACs

    def test_dhrnet_matches_the_authors_profile(self):
        # DHR_Net.py ends with a thop profile at 224x224 that prints "GFLOPs :0.06, Params : 0.06".
        # thop has no rule for GroupNorm and skips the scalars of the channel attention.
        self.assertEqual(round(count(DHRNet()) / 1e6, 3), 0.065)
        if thop is not None:
            macs, params = thop.profile(DHRNet().eval(), inputs=(torch.zeros(1, 3, 224, 224),), verbose=False)
            self.assertEqual((round(macs / 1e9, 2), round(params / 1e6, 2)), (0.06, 0.06))

    def test_compute_matches_the_papers(self):
        self.assertAlmostEqual(gmac(get_model('egeunet_orig'), 256, 256), 0.072, delta=0.001)
        self.assertAlmostEqual(gmac(EDANetOrig(19), 512, 1024), 8.97, delta=0.2)


class TrainerConventionTest(unittest.TestCase):
    def test_outputs_and_gradients_at_every_training_scale(self):
        for name, (_, n_out) in ORIGINALS.items():
            torch.manual_seed(0)
            model = get_model(name).train()
            for size in (256, 352, 448):
                with self.subTest(name, size=size):
                    model.zero_grad()
                    outputs = model(torch.randn(2, 3, size, size))
                    outputs = outputs if isinstance(outputs, (list, tuple)) else [outputs]
                    self.assertEqual(len(outputs), n_out)
                    for out in outputs:
                        self.assertEqual(tuple(out.shape), (2, 1, size, size))
                        self.assertTrue(torch.isfinite(out).all())
                    sum(out.mean() for out in outputs).backward()
                    missing = [n for n, p in model.named_parameters() if p.grad is None]
                    self.assertEqual(missing, UNUSED.get(name, []))

    def test_evaluation_returns_the_last_training_output(self):
        for name in ORIGINALS:
            with self.subTest(name):
                torch.manual_seed(0)
                model = get_model(name).eval()
                x = torch.randn(2, 3, 256, 256)
                with torch.no_grad():
                    plain = model(x)
                    model.training = True        # the network returns its list, its layers stay in evaluation mode
                    listed = model(x)
                self.assertEqual(tuple(plain.shape), (2, 1, 256, 256))
                if isinstance(listed, (list, tuple)):
                    listed = listed[-1]
                self.assertTrue(torch.equal(plain, listed))

    def test_no_pretrained_weights_are_fetched(self):
        refuse = mock.Mock(side_effect=AssertionError('download attempted'))
        with mock.patch('torch.hub.load_state_dict_from_url', refuse), mock.patch('torch.hub.download_url_to_file', refuse):
            for name in ORIGINALS:
                get_model(name)
        refuse.assert_not_called()


if __name__ == '__main__':
    unittest.main()
