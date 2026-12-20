import unittest

import torch
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from models import get_model
from models._pid_family import PID_V2_MODELS
from models.polyppid_v2 import PolypPIDV2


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


if __name__ == '__main__':
    unittest.main()
