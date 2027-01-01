"""Tests of the E(2)-U-Net baseline (models/e2unet.py); skipped when e2cnn is not installed."""
import copy
import importlib.util
import os
import re
import tempfile
import unittest

import torch
from torch.utils.flop_counter import FlopCounterMode

HAS_E2CNN = importlib.util.find_spec('e2cnn') is not None
if HAS_E2CNN:
    from e2cnn import nn as enn
    from loss import get_loss
    from models import get_model, list_models
    list_models()                                   # fills the registry before the direct import below
    from models.e2unet import pooling
    from utils.checkpoint import Checkpointer


def turn_errors(model, size):
    """Largest deviation from turning with the image, for 90, 180 and 270 degrees, relative to the output spread."""
    x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        straight = model(x)
        return [(model(x.rot90(k, (-2, -1))) - straight.rot90(k, (-2, -1))).abs().max().item() / straight.std().item()
                for k in (1, 2, 3)]


def settled(model):
    torch.manual_seed(0)
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(2, 3, 64, 64))
    return model.eval()


@unittest.skipUnless(HAS_E2CNN, 'needs e2cnn (requirements.txt)')
class E2UNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = get_model('e2unet')
        cls.fresh_keys = set(cls.model.state_dict())
        settled(cls.model)

    def test_parameters(self):
        self.assertEqual(sum(p.numel() for p in get_model('polyporient').parameters()), 873_844)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 873_479)
        self.assertEqual((self.model.encoder_fields, self.model.decoder_fields), ([4, 6, 12, 22, 21], [11, 6, 3, 4]))
        self.assertEqual(self.model.checkpoint_architecture, 'e2unet.v1.c8')

    def test_c4_fallback(self):
        torch.manual_seed(0)
        model = get_model('e2unet_c4')
        self.assertEqual(sum(p.numel() for p in model.parameters()), 903_891)
        self.assertEqual((model.encoder_fields, model.decoder_fields), ([4, 8, 16, 32, 31], [16, 8, 4, 4]))
        self.assertLess(max(turn_errors(settled(model), 96)), 1e-4)

    def test_turns_with_the_image(self):
        self.assertLess(max(turn_errors(self.model, 96)), 1e-4)
        # with the pooling of the authors' code (blur at stride 2), the network does not turn with the image
        strided = copy.deepcopy(self.model)
        for down in strided.downs:
            down.pool = enn.SequentialModule(*pooling(down.in_type, centred=False))
        self.assertGreater(min(turn_errors(strided.eval(), 96)), 1e-1)

    def test_checkpoints_do_not_depend_on_the_mode(self):
        model = copy.deepcopy(self.model)
        state = model.state_dict()
        self.assertEqual(set(state), self.fresh_keys)
        self.assertEqual(set(model.train().state_dict()), self.fresh_keys)
        self.assertFalse([k for k in state if re.search(r'body\.\d+\.filter$', k)])   # no expanded filter
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            reference = self.model(x)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'best.pth')
            torch.save({'state_dict': self.model.state_dict(), 'model_architecture': 'e2unet.v1.c8'}, path)
            for mode in (True, False):
                other = copy.deepcopy(self.model).train()
                with torch.no_grad():
                    for p in other.parameters():
                        p.add_(1.0)
                other.train(mode)                    # in eval mode, the filters of the changed weights are expanded
                Checkpointer.load(other, path, device=torch.device('cpu'))
                with torch.no_grad():
                    self.assertTrue(torch.equal(other.eval()(x), reference), f'loaded in train mode: {mode}')

    def test_export(self):
        model = copy.deepcopy(self.model).train()
        plain = model.export()
        self.assertTrue(model.training)
        self.assertFalse(plain.training)
        self.assertFalse([m for m in plain.modules() if type(m).__module__.startswith('e2cnn')])
        model.eval()
        for size in (96, 100):                       # 100 is not a multiple of 16: the upsampled maps are padded
            x = torch.randn(1, 3, size, size)
            with torch.no_grad():
                a, b = model(x), plain(x)
            self.assertEqual(a.shape, (1, 1, size, size))
            self.assertLess((a - b).abs().max().item(), 1e-5 * a.abs().max().item())

    def test_profiler_counts(self):
        import thop
        model, x = copy.deepcopy(self.model), torch.randn(1, 3, 96, 96)
        plain = model.export()
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            plain(x)
        macs, _ = thop.profile(model, inputs=(x,), custom_ops=model.profiling_custom_ops(), verbose=False)
        plain_macs, _ = thop.profile(plain, inputs=(x,), custom_ops=plain.profiling_custom_ops(), verbose=False)
        self.assertAlmostEqual(macs / plain_macs, 1, places=9)
        self.assertAlmostEqual(macs / (counter.get_total_flops() / 2), 1, delta=.01)

    def test_profiler_times_the_exported_network(self):
        from utils.edge_profiler import EdgeProfiler
        model, calls = copy.deepcopy(self.model), []
        export = model.export
        model.export = lambda: calls.append(1) or export()
        result = EdgeProfiler(model, testsize=64, device=torch.device('cpu')).profile(measure_cpu=True)
        self.assertEqual(len(calls), 2 if torch.cuda.is_available() else 1)
        self.assertEqual(result['Params (M)'], 873_479 / 1e6)
        self.assertGreater(result['FLOPs (G)'], 0)
        self.assertGreater(result['CPU Latency (ms)'], 0)

    def test_training_step(self):
        torch.manual_seed(0)
        model = copy.deepcopy(self.model).train()
        before = [p.detach().clone() for p in model.parameters()]
        optimizer = torch.optim.Adam(model.parameters(), 1e-4)
        x, y = torch.randn(2, 3, 64, 64), (torch.rand(2, 1, 64, 64) > .5).float()
        loss = get_loss('structure_loss')(model(x), y)
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(before, model.parameters())))


if __name__ == '__main__':
    unittest.main()
