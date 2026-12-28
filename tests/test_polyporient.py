import copy
import unittest

import torch
from torch.utils.flop_counter import FlopCounterMode

from models import get_model, list_models

list_models()

from models.polyporient import CONFIGS, STD, BankConv, OrientedConv, PolypOrient, orientation_tables

NAMES = [f'polyporient_{kind}{suffix}' for kind in CONFIGS for suffix in ('', '_in')]

def settle(model, size=128):
    torch.manual_seed(0)
    model.train()
    with torch.no_grad():
        for _ in range(60):
            model(torch.randn(2, 3, size, size))
    return model.eval()

class PolypOrientTest(unittest.TestCase):
    def test_under_one_million_parameters(self):
        for name in NAMES + ['edanet_eq', 'edanet_eq_v1']:
            with self.subTest(name):
                self.assertLess(sum(p.numel() for p in get_model(name).parameters()), 1_000_000)
        self.assertEqual(sum(p.numel() for p in get_model('polyporient').parameters()), 873_844)

    def test_short_name_is_the_selected_candidate(self):
        torch.manual_seed(0)
        short = get_model('polyporient').state_dict()
        torch.manual_seed(0)
        full = get_model('polyporient_c8_in').state_dict()
        self.assertEqual(list(short), list(full))
        for key in short:
            self.assertTrue(torch.equal(short[key], full[key]), key)

    def test_outputs_and_gradients_at_every_training_scale(self):
        for kind in CONFIGS:
            model = PolypOrient(kind, input_norm=True).train()
            for size in (256, 352, 448):
                with self.subTest(kind, size=size):
                    model.zero_grad()
                    outputs = model(torch.randn(2, 3, size, size))
                    self.assertEqual([tuple(o.shape) for o in outputs], [(2, 1, size, size)] * 4)
                    sum(o.square().mean() for o in outputs).backward()
                    self.assertEqual([n for n, p in model.named_parameters() if p.grad is None], [])

    def test_mixed_precision_keeps_everything_finite(self):
        for kind in CONFIGS:
            with self.subTest(kind):
                model = PolypOrient(kind, input_norm=True).train()
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    loss = sum(o.float().square().mean() for o in model(torch.randn(2, 3, 128, 128)))
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
                self.assertEqual({p.grad.dtype for p in model.parameters()}, {torch.float32})

    def test_eval_returns_the_last_training_output(self):
        for kind in CONFIGS:
            with self.subTest(kind):
                model, x = settle(PolypOrient(kind)), torch.randn(1, 3, 128, 128)
                with torch.no_grad():
                    plain = model(x)
                    model.training = True
                    self.assertTrue(torch.equal(plain, model(x)[-1]))

    def test_every_weight_starts_small(self):
        for kind in CONFIGS:
            with self.subTest(kind):
                for name, p in PolypOrient(kind).named_parameters():
                    if p.numel() >= 200 and 'bn' not in name and p.dim() > 1:
                        self.assertAlmostEqual(p.std().item() / STD, 1, delta=.25, msg=name)

    def test_control_keeps_the_layers_of_edanet(self):
        for base_name, control_name in (('edanet_orig', 'edanet_eq'), ('edanet', 'edanet_eq_v1')):
            with self.subTest(control_name):
                torch.manual_seed(0)
                base, control = get_model(base_name), get_model(control_name)
                self.assertEqual([(n, p.shape) for n, p in base.named_parameters()],
                                 [(n, p.shape) for n, p in control.named_parameters()])
                for name, layer in control.named_modules():
                    if isinstance(layer, torch.nn.Conv2d) and layer.weight.numel() >= 200:
                        self.assertAlmostEqual(layer.weight.std().item() / STD, 1, delta=.25, msg=name)
                control.load_state_dict(base.state_dict())
                x = torch.randn(1, 3, 64, 64)
                with torch.no_grad():
                    self.assertTrue(torch.allclose(control.eval()(x), 10 * base.eval()(x), atol=1e-5))

    def test_selection_still_builds_the_control_it_was_run_with(self):
        import select_architecture as sel
        self.assertIn('edanet_eq', sel.ARMS)
        self.assertEqual(sel.BUILD, {'edanet_eq': 'edanet_eq_v1'})
        self.assertEqual(sum(p.numel() for p in get_model('edanet_eq_v1').parameters()), 613_664)

    def test_bank_is_one_shared_parameter(self):
        model = copy.deepcopy(PolypOrient('bank'))
        layers = [m for m in model.modules() if isinstance(m, BankConv)]
        self.assertGreater(len(layers), 20)
        self.assertTrue(all(layer.bank is model.bank for layer in layers))
        self.assertEqual(sum(n.endswith('templates') for n in model.state_dict()), 1)
        other = PolypOrient('bank')
        other.load_state_dict(model.state_dict())
        self.assertTrue(torch.equal(other.eval()(torch.ones(1, 3, 64, 64)), model.eval()(torch.ones(1, 3, 64, 64))))

    def test_orientations_form_the_rotation_group(self):
        relative, position = orientation_tables()
        for a in range(8):
            self.assertEqual(sorted(position[a].tolist()), list(range(9)))
            for b in range(8):
                self.assertTrue(torch.equal(position[a][position[b]], position[(a + b) % 8]))
                self.assertEqual((a + relative[a, b].item()) % 8, b)
        kernel = torch.arange(9.)
        self.assertTrue(torch.equal(kernel[position[2]].view(3, 3), kernel.view(3, 3).rot90(1)))

    def test_c8_prediction_turns_with_the_image(self):
        x = torch.randn(1, 3, 128, 128)
        errors = {}
        for kind in ('c8', 'ind'):
            model = settle(PolypOrient(kind, input_norm=True))
            with torch.no_grad():
                straight = model(x)
                errors[kind] = max((model(x.rot90(k, (-2, -1))) - straight.rot90(k, (-2, -1))).abs().max().item()
                                   for k in (1, 2, 3)) / straight.std().item()
        self.assertLess(errors['c8'], 1e-3)
        self.assertGreater(errors['ind'], 1e-1)

    def test_profiler_counts_layers_that_build_their_own_kernel(self):
        import thop
        for kind in ('ind', 'bank', 'c8'):
            with self.subTest(kind):
                model, x = PolypOrient(kind).eval(), torch.randn(1, 3, 128, 128)
                with torch.no_grad(), FlopCounterMode(display=False) as counter:
                    model(x)
                macs, _ = thop.profile(model, inputs=(x,), custom_ops=model.profiling_custom_ops(), verbose=False)
                self.assertAlmostEqual(macs / (counter.get_total_flops() / 2), 1, delta=.05)

if __name__ == '__main__':
    unittest.main()
