import unittest

import torch
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from models import get_model
from models._pid_family import PID_V2_MODELS
from models.polyppid_v2 import ABLATIONS, ConcatFusion, PolypPIDV2


class PolypPIDV2Test(unittest.TestCase):
    def test_under_one_million_parameters(self):
        self.assertLess(sum(p.numel() for p in PolypPIDV2(pretrained=False).parameters()), 1_000_000)

    def test_outputs_and_gradients_at_every_training_scale(self):
        model = PolypPIDV2(pretrained=False).train()
        for size in (256, 352, 448):
            model.zero_grad()
            outputs, boundary = model(torch.randn(2, 3, size, size), return_aux=True)
            self.assertEqual([tuple(o.shape) for o in outputs], [(2, 1, size, size)] * 4)
            self.assertEqual(tuple(boundary.shape), (2, 1, size // 4, size // 4))
            (sum(o.square().mean() for o in outputs) + boundary.square().mean()).backward()
        self.assertEqual([n for n, p in model.named_parameters() if p.grad is None], [])

    def test_registered_model_starts_from_imagenet_weights(self):
        self.assertIn('polyppid_v2', PID_V2_MODELS)
        source = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2).features[:15].state_dict()
        for name, value in get_model('polyppid_v2').encoder.state_dict().items():
            self.assertTrue(torch.equal(value, source[name]), name)

    def test_eval_returns_fine_prediction_last(self):
        model = PolypPIDV2(pretrained=False).eval()
        x = torch.randn(1, 3, 352, 352)
        with torch.no_grad():
            plain, (aux, _) = model(x), model(x, return_aux=True)
        self.assertEqual(len(plain), 4)
        self.assertTrue(torch.equal(plain[-1], aux[-1]))

    def test_ablations(self):
        x = torch.randn(2, 3, 256, 256)
        for name, options in ABLATIONS.items():
            with self.subTest(name):
                self.assertIn(f'polyppid_v2_{name}', PID_V2_MODELS)
                model = PolypPIDV2(**{**options, 'pretrained': False}).train()
                self.assertLess(sum(p.numel() for p in model.parameters()), 1_000_000)
                outputs, boundary = model(x, return_aux=True)
                (sum(o.square().mean() for o in outputs) + boundary.square().mean()).backward()
                self.assertEqual([n for n, p in model.named_parameters() if p.grad is None], [])

    def test_ablations_are_registered_as_described(self):
        stage = {name: get_model(f'polyppid_v2_{name}').stages[0] for name in ABLATIONS if name != 'scratch'}
        self.assertIsInstance(stage['unet'], ConcatFusion)
        self.assertIsNone(stage['fixed'].gains)
        self.assertEqual([stage[n].terms for n in ('no_p', 'no_i', 'no_d')], ['id', 'pd', 'pi'])
        self.assertFalse(stage['no_bgate'].boundary_gate)


if __name__ == '__main__':
    unittest.main()
