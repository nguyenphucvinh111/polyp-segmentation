"""NanoNet-A, -B and -C as in the official Keras code, ported to PyTorch.

Reference:
    Jha, D., Tomar, N. K., Ali, S., Riegler, M. A., Johansen, H. D., Johansen, D., de Lange, T.,
    & Halvorsen, P. (2021). NanoNet: Real-Time Polyp Segmentation in Video Capsule
    Endoscopy and Colonoscopy. IEEE CBMS 2021. arXiv:2104.11138.
    Official code: https://github.com/DebeshJha/NanoNet (model.py, se.py; Keras).

The port follows model.py:

* Encoder: Keras MobileNetV2 (alpha 0.50 for A, 0.35 for B and C) up to
  ``block_6_expand_relu`` (1/8). The skips are the input image,
  ``block_1_expand_relu`` (1/2) and ``block_3_expand_relu`` (1/4). Keras details are
  kept: the "same" padding of stride-2 layers (zero row and column at the bottom and
  right), ReLU6, BatchNorm eps 1e-3 and momentum 0.999, and convolutions without bias.
* Decoder: residual_block(encoder output, 192 / 128 / 48), then three steps. Each step
  is a 1x1 conv + BN + ReLU on the skip, x2 bilinear upsampling, concatenation and
  residual_block(f) with f = [32, 64, 128] (A), [32, 64, 96] (B) or [16, 24, 32] (C),
  coarse to fine.
* residual_block, exactly as written: 1x1 conv (f/4), BN, ReLU, 3x3 conv (f/4), BN,
  ReLU, 3x3 conv (f), BN. In the official code the 1x1 shortcut convolution is computed
  but then overwritten (``s = BatchNormalization()(x)``), so the shortcut is a second
  BatchNorm of the main branch and the 1x1 conv is not part of the model. Then
  addition, ReLU, and squeeze-and-excitation with ratio 16 (two dense layers without
  bias).
* Output: 1x1 conv to one channel. The official sigmoid is left to the loss, as for the
  other models. Keras defaults are kept in the decoder: biases in the convolutions,
  BatchNorm eps 1e-3 and momentum 0.99, Glorot-uniform kernels, He-normal dense layers.

Parameter count: Keras counts BatchNorm moving statistics as (non-trainable) parameters.
Counting them the same way gives the paper's Table II numbers exactly: 235,425 (A),
132,049 (B) and 36,561 (C). As trainable PyTorch parameters these are 230,737 (A),
128,321 (B) and 34,073 (C).

Pretraining: the official encoder uses ImageNet weights (``weights="imagenet"``). Here
it is trained from scratch like the other baselines, which should be stated in the paper.

The repo's earlier ``nanonet`` (models/nanonet.py) is a different network: a full-width
MobileNetV2 down to 1/32, four decoder stages and 2.70M parameters.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model

KERAS_EPS = 1e-3


def _make_divisible(v, divisor=8, min_value=None):
    """keras.applications.mobilenet_v2._make_divisible."""
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def _bn(channels, keras_momentum):
    return nn.BatchNorm2d(channels, eps=KERAS_EPS, momentum=1 - keras_momentum)


class SamePad(nn.Module):
    """TensorFlow "same" padding for a stride-2 3x3 layer (extra zeros at the bottom and right)."""

    def forward(self, x):
        pads = []
        for n in (x.shape[-1], x.shape[-2]):
            total = max((math.ceil(n / 2) - 1) * 2 + 3 - n, 0)
            pads += [total // 2, total - total // 2]
        return F.pad(x, pads)


class InvertedResidual(nn.Module):
    """keras.applications.mobilenet_v2._inverted_res_block; ``expand`` is kept apart for the skips."""

    def __init__(self, in_channels, filters, alpha, stride, expansion, block_id):
        super().__init__()
        out_channels = _make_divisible(int(filters * alpha), 8)
        hidden = expansion * in_channels
        self.expand = (nn.Sequential(nn.Conv2d(in_channels, hidden, 1, bias=False), _bn(hidden, .999), nn.ReLU6())
                       if block_id else nn.Identity())
        self.depthwise = nn.Sequential(
            SamePad() if stride == 2 else nn.Identity(),
            nn.Conv2d(hidden, hidden, 3, stride=stride, padding=0 if stride == 2 else 1, groups=hidden, bias=False),
            _bn(hidden, .999), nn.ReLU6())
        self.project = nn.Sequential(nn.Conv2d(hidden, out_channels, 1, bias=False), _bn(out_channels, .999))
        self.residual = in_channels == out_channels and stride == 1
        self.out_channels = out_channels

    def forward(self, x):
        out = self.project(self.depthwise(self.expand(x)))
        return x + out if self.residual else out


class MobileNetV2ToBlock6(nn.Module):
    """MobileNetV2 up to block_6_expand_relu; returns the three skips and the 1/8 features."""

    # (filters, stride, expansion) of blocks 0 to 5
    BLOCKS = [(16, 1, 1), (24, 2, 6), (24, 1, 6), (32, 2, 6), (32, 1, 6), (32, 1, 6)]

    def __init__(self, alpha, in_channels=3):
        super().__init__()
        first = _make_divisible(32 * alpha, 8)
        self.stem = nn.Sequential(SamePad(), nn.Conv2d(in_channels, first, 3, stride=2, bias=False),
                                  _bn(first, .999), nn.ReLU6())
        blocks, channels = [], first
        for block_id, (filters, stride, expansion) in enumerate(self.BLOCKS):
            blocks.append(InvertedResidual(channels, filters, alpha, stride, expansion, block_id))
            channels = blocks[-1].out_channels
        self.blocks = nn.ModuleList(blocks)
        self.block6_expand = nn.Sequential(nn.Conv2d(channels, 6 * channels, 1, bias=False),
                                           _bn(6 * channels, .999), nn.ReLU6())
        self.skip_channels = [in_channels, blocks[1].expand[0].out_channels, blocks[3].expand[0].out_channels]
        self.out_channels = 6 * channels

    def forward(self, image):
        x = self.blocks[0](self.stem(image))
        e1 = self.blocks[1].expand(x)                                   # block_1_expand_relu, 1/2
        x = self.blocks[1].project(self.blocks[1].depthwise(e1))
        x = self.blocks[2](x)
        e3 = self.blocks[3].expand(x)                                   # block_3_expand_relu, 1/4
        x = self.blocks[3].project(self.blocks[3].depthwise(e3))
        x = self.blocks[5](self.blocks[4](x))
        return [image, e1, e3], self.block6_expand(x)                   # block_6_expand_relu, 1/8


class SqueezeExcite(nn.Module):
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // ratio, bias=False)
        self.fc2 = nn.Linear(channels // ratio, channels, bias=False)

    def forward(self, x):
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean((2, 3))))))
        return x * w[:, :, None, None]


class ResidualBlock(nn.Module):
    """residual_block of model.py, with its shortcut as actually connected (see module docstring)."""

    def __init__(self, in_channels, filters):
        super().__init__()
        q = filters // 4
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, q, 1), _bn(q, .99), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(q, q, 3, padding=1), _bn(q, .99), nn.ReLU())
        self.conv3 = nn.Sequential(nn.Conv2d(q, filters, 3, padding=1), _bn(filters, .99))
        self.shortcut_bn = _bn(filters, .99)
        self.se = SqueezeExcite(filters)

    def forward(self, x):
        x = self.conv3(self.conv2(self.conv1(x)))
        return self.se(F.relu(x + self.shortcut_bn(x)))


class NanoNetOrig(nn.Module):
    VARIANTS = {'A': (0.50, 192, (32, 64, 128)), 'B': (0.35, 128, (32, 64, 96)), 'C': (0.35, 48, (16, 24, 32))}

    def __init__(self, variant='A', num_classes: int = 1, in_channels: int = 3):
        super().__init__()
        alpha, bottom, f = self.VARIANTS[variant]
        self.encoder = MobileNetV2ToBlock6(alpha, in_channels)
        self.bottom = ResidualBlock(self.encoder.out_channels, bottom)
        self.skips, self.blocks = nn.ModuleList(), nn.ModuleList()
        channels = bottom
        for i in range(1, 4):                                           # coarse to fine
            skip_in, width = self.encoder.skip_channels[-i], f[-i]
            self.skips.append(nn.Sequential(nn.Conv2d(skip_in, width, 1), _bn(width, .99), nn.ReLU()))
            self.blocks.append(ResidualBlock(channels + width, width))
            channels = width
        self.head = nn.Conv2d(channels, num_classes, 1)
        self._keras_init()

    def _keras_init(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)                 # glorot_uniform
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):                         # he_normal (truncated)
                std = math.sqrt(2 / module.in_features) / .87962566103423978
                nn.init.trunc_normal_(module.weight, std=std, a=-2 * std, b=2 * std)

    def forward(self, x):
        skips, x = self.encoder(x)
        x = self.bottom(x)
        for i, (skip, block) in enumerate(zip(self.skips, self.blocks), start=1):
            s = skip(skips[-i])
            x = F.interpolate(x, size=s.shape[-2:], mode='bilinear', align_corners=False)
            x = block(torch.cat([x, s], 1))
        return self.head(x)

    def keras_parameter_count(self):
        """Parameters as Keras counts them: trainable ones plus BatchNorm moving mean and variance."""
        stats = sum(m.running_mean.numel() + m.running_var.numel()
                    for m in self.modules() if isinstance(m, nn.BatchNorm2d))
        return sum(p.numel() for p in self.parameters()) + stats


@register_model('nanonet_orig')
class NanoNetAOrig(NanoNetOrig):
    def __init__(self, num_classes: int = 1, in_channels: int = 3):
        super().__init__('A', num_classes, in_channels)


@register_model('nanonet_b_orig')
class NanoNetBOrig(NanoNetOrig):
    def __init__(self, num_classes: int = 1, in_channels: int = 3):
        super().__init__('B', num_classes, in_channels)


@register_model('nanonet_c_orig')
class NanoNetCOrig(NanoNetOrig):
    def __init__(self, num_classes: int = 1, in_channels: int = 3):
        super().__init__('C', num_classes, in_channels)
