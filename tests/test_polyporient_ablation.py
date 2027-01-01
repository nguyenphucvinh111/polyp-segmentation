import unittest

import torch
from torch.utils.flop_counter import FlopCounterMode

from models import get_model, list_models

list_models()

from models.polyporient import OrientedConv, PolypOrient, orientation_tables
from models.polyporient_ablation import (ABLATIONS, FULL, MATCHED_IND, PERM_RING, RING, PolypOrientAblation, RingConv,
                                       config, named_kernels, ring_tables)
from paper.scripts import choose_perm_ring
from tests.test_polyporient import settle

WIDE = {'no_rr_wide': 6_990_724, 'c4_wide': 1_747_684, 'c2_wide': 3_495_364}

def built(make, seed=0):
    torch.manual_seed(seed)
    model = make()
    return model, torch.get_rng_state()

def size(model):
    return sum(p.numel() for p in model.parameters())

class VariantTest(unittest.TestCase):
    def test_full_and_no_fov_are_the_trained_models(self):
        for variant, input_norm in (('full', True), ('no_fov', False)):
            with self.subTest(variant):
                ours, our_state = built(lambda: PolypOrientAblation(variant))
                theirs, their_state = built(lambda: PolypOrient('c8', input_norm=input_norm))
                self.assertEqual(list(ours.state_dict()), list(theirs.state_dict()))
                for key, value in theirs.state_dict().items():
                    self.assertTrue(torch.equal(ours.state_dict()[key], value), key)
                self.assertTrue(torch.equal(our_state, their_state))
                x = torch.randn(2, 3, 96, 96)
                for a, b in zip(ours.train()(x), theirs.train()(x)):
                    self.assertTrue(torch.equal(a, b))
                self.assertTrue(torch.equal(ours.eval()(x), theirs.eval()(x)))

    def test_every_variant_leaves_the_generator_where_the_full_model_does(self):
        _, expected = built(lambda: PolypOrient('c8', input_norm=True), seed=3)
        for name in ABLATIONS:
            with self.subTest(name):
                _, state = built(lambda: get_model(f'polyporient_abl_{name}'), seed=3)
                self.assertTrue(torch.equal(state, expected))

    def test_variants_with_the_full_shapes_start_from_its_weights(self):
        reference = built(lambda: PolypOrientAblation('full'))[0].state_dict()
        for name in ('no_fov', 'global_std'):
            with self.subTest(name):
                weights = built(lambda: PolypOrientAblation(name))[0].state_dict()
                self.assertEqual(len(weights), len(reference))
                for key, value in weights.items():
                    self.assertTrue(torch.equal(value, reference[key]), key)

    def test_default_initialisation_is_that_of_the_equivalent_convolution(self):
        fans = {key: fan for key, _, fan in named_kernels(PolypOrientAblation('no_aci'))}
        self.assertEqual(fans['stem.0.weight'], 3 * 9)
        self.assertEqual(fans['stem.1.weight'], 32 * 9)
        self.assertEqual(fans['heads.0.conv.weight'], 64)
        self.assertEqual(fans['project.0.weight'], 128)
        for name in ('no_aci',):
            model = PolypOrientAblation(name)
            with self.subTest(name):
                for key, weight, fan in named_kernels(model):
                    bound = fan ** -.5
                    self.assertLessEqual(weight.abs().max().item(), bound, key)
                    if weight.numel() >= 2000:
                        self.assertAlmostEqual(weight.std().item() * (3 * fan) ** .5, 1, delta=.1, msg=key)
                self.assertEqual([head.gain for head in model.heads], [1.0] * 4)
        for name in ('full', 'no_rr', 'c4'):
            self.assertEqual({head.gain for head in PolypOrientAblation(name).heads}, {10.0})

    def test_parameter_budget(self):
        full = size(PolypOrient('c8', input_norm=True))
        for name in ABLATIONS:
            with self.subTest(name):
                count = size(PolypOrientAblation(name))
                if name in WIDE:
                    self.assertEqual(count, WIDE[name])
                else:
                    self.assertLess(count, 1_000_000)
                    self.assertLess(abs(count / full - 1), .02)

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
        for turn in range(4):
            self.assertTrue(torch.equal(kernel[:, turn], kernel[:, 0].rot90(turn, (-2, -1))))

    def test_perm_is_the_full_model_with_a_scrambled_ring(self):
        self.assertEqual(choose_perm_ring.choose(), (PERM_RING, 248))
        self.assertEqual(choose_perm_ring.RING, RING)
        self.assertFalse(choose_perm_ring.passes(RING))
        full, full_state = built(lambda: PolypOrientAblation('full'))
        perm, perm_state = built(lambda: PolypOrientAblation('perm'))
        self.assertTrue(torch.equal(perm_state, full_state))
        self.assertEqual(list(perm.state_dict()), list(full.state_dict()))
        for key, value in full.state_dict().items():
            self.assertTrue(torch.equal(perm.state_dict()[key], value), key)
        import thop
        x = torch.randn(1, 3, 128, 128)
        cost = [thop.profile(model.eval(), inputs=(x,), custom_ops=model.profiling_custom_ops(), verbose=False)
                for model in (full, perm)]
        self.assertEqual(cost[0], cost[1])
        torch.manual_seed(0)
        layer = RingConv(3, 16, lift=True, turns=8, ring=PERM_RING)
        kernel = layer.kernel().reshape(2, 8, 3, 3, 3)
        base = kernel[:, 0]
        self.assertTrue(torch.equal(base.flatten(-2), layer.weight.data))
        grid = [base.rot90(turn, (-2, -1)) for turn in range(4)]
        grid += [image.flip(-1) for image in grid]
        for turn in range(1, 8):
            copy = kernel[:, turn]
            with self.subTest(turn=turn):
                self.assertTrue(torch.equal(copy.flatten(-2).sort(-1).values, base.flatten(-2).sort(-1).values))
                self.assertTrue(torch.equal(copy[..., 1, 1], base[..., 1, 1]))
                self.assertFalse(any(torch.equal(copy, image) for image in grid))

    def test_rotation_invariance_comes_from_ring_rotation(self):
        x = torch.randn(1, 3, 128, 128)
        exact = {'full': (1, 2, 3), 'c4': (1, 2, 3), 'c4_wide': (1, 2, 3), 'c2': (2,), 'c2_wide': (2,),
                 'no_fov': (1, 2, 3), 'no_rr': (), 'perm': ()}
        for name, turns in exact.items():
            model = settle(PolypOrientAblation(name))
            with torch.no_grad(), self.subTest(name):
                straight = model(x)
                for k in (1, 2, 3):
                    error = (model(x.rot90(k, (-2, -1))) - straight.rot90(k, (-2, -1))).abs().max().item()
                    error /= straight.std().item()
                    (self.assertLess if k in turns else self.assertGreater)(error, 1e-3 if k in turns else 1e-1)

    def test_initialisation_factorial(self):
        reference = dict(PolypOrientAblation('full').named_parameters())
        for name, gain, init, scale in (('aci_gain1', 1.0, 'aci', 1.0), ('default_gain10', 10.0, 'default', None),
                                        ('sigma_0p001', 10.0, 'aci', 1 / 3), ('sigma_0p01', 10.0, 'aci', 10 / 3)):
            torch.manual_seed(0)
            model = PolypOrientAblation(name)
            with self.subTest(name):
                self.assertEqual({head.gain for head in model.heads}, {gain})
                self.assertEqual(model.cfg['init'], init)
                if scale is not None:
                    torch.manual_seed(0)
                    full = dict(PolypOrientAblation('full').named_parameters())
                    for key, _, _ in named_kernels(model):
                        self.assertTrue(torch.allclose(dict(model.named_parameters())[key], full[key] * scale), key)

    def test_outputs_and_gradients(self):
        for name in ABLATIONS:
            model = PolypOrientAblation(name).train()
            with self.subTest(name):
                outputs = model(torch.randn(2, 3, 64, 64))
                outputs = outputs if isinstance(outputs, list) else [outputs]
                self.assertEqual(len(outputs), 4)
                self.assertTrue(all(o.shape == (2, 1, 64, 64) for o in outputs))
                sum(o.square().mean() for o in outputs).backward()
                for key, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, key)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), key)
                self.assertEqual(model.eval()(torch.randn(1, 3, 64, 64)).shape, (1, 1, 64, 64))
        for name in ('c4', 'no_rr'):
            model = PolypOrientAblation(name).train()
            for side in (256, 352, 448):
                with self.subTest(name, side=side):
                    self.assertEqual(model(torch.randn(1, 3, side, side))[-1].shape, (1, 1, side, side))

    def test_profiler_counts_ring_convolutions(self):
        import thop
        for name in ('c4', 'no_rr', 'full', 'perm'):
            with self.subTest(name):
                model, x = PolypOrientAblation(name).eval(), torch.randn(1, 3, 128, 128)
                with torch.no_grad(), FlopCounterMode(display=False) as counter:
                    model(x)
                macs, _ = thop.profile(model, inputs=(x,), custom_ops=model.profiling_custom_ops(), verbose=False)
                self.assertAlmostEqual(macs / (counter.get_total_flops() / 2), 1, delta=.05)

if __name__ == '__main__':
    unittest.main()
