"""ENet as written by its authors.

Reference:
    Paszke, A., Chaurasia, A., Kim, S., & Culurciello, E. (2016).
    ENet: A Deep Neural Network Architecture for Real-Time Semantic Segmentation.
    arXiv:1606.02147.

This is a PyTorch port of the authors' Torch7 code (https://github.com/e-lab/ENet-training,
train/models/encoder.lua and decoder.lua), layer for layer:

* Initial block: 3x3 stride-2 conv 3 -> 13 (with bias) concatenated with 2x2 max
  pooling, then BN and PReLU.
* Encoder bottleneck: a 1x1 projection (2x2 stride 2 when downsampling) to out/4
  channels, BN, PReLU. Then the main convolution: 3x3 (with bias), dilated 3x3 (with
  bias), or asymmetric 1x5 (no bias) followed by 5x1 (with bias) with no BN between.
  Then BN, PReLU, a 1x1 expansion, BN and spatial dropout: 0.01 in the first five
  bottlenecks and 0.1 after. The other branch is the identity, with max pooling and
  zero channel padding when downsampling. The two are added and a PReLU follows.
* Stages 2 and 3: regular, dilated 2, asymmetric 5, dilated 4, regular, dilated 8,
  asymmetric 5, dilated 16 (stage 2 is preceded by the downsampling bottleneck 2.0).
* Decoder bottleneck: 1x1 to out/4, BN, ReLU. Then a 3x3 conv, or a 3x3 stride-2
  transposed conv when upsampling (both with bias). Then BN, ReLU, 1x1 expansion and BN.
  The other branch is a 1x1 conv and BN when the width changes, followed by max unpooling
  with the indices of the matching encoder pooling. The two are added and a ReLU follows.
  There is no dropout.
* Stages 4 and 5: up 128 -> 64, two 64 -> 64, up 64 -> 16, one 16 -> 16. Then a 2x2
  stride-2 transposed conv to the classes (with bias).

BatchNorm uses eps 1e-3, as in the Torch code. The authors train in two stages: first the
encoder on downsampled labels, then the whole network. Here the whole network is trained
at once with the shared recipe. No pretrained weights are used, as in the paper.

The well-known PyTorch port (davidtvs/PyTorch-ENet) differs from the Torch code. It uses
in/4 channels in the down- and upsampling bottlenecks, BN and an activation between the
asymmetric convolutions and after the last 1x1, and 3x3 pooling in the initial block. The
repo's earlier ``enet`` (models/enet.py) also replaces the decoder with bilinear
upsampling and two 3x3 convolutions.

Parameters: 363,141 with one class and 364,376 with 20. The ENet paper gives 0.37M,
and the EDANet paper lists ENet as 0.36M. Compute: 3.93 GMac at 1024x512 with 20 classes;
the ESPNetv2 paper lists ENet at 3.8B FLOPs at that size.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model

EPS = 1e-3


def bn(channels):
    return nn.BatchNorm2d(channels, eps=EPS)


class InitialBlock(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels - in_channels, 3, stride=2, padding=1)
        self.bn = bn(out_channels)
        self.prelu = nn.PReLU(out_channels)

    def forward(self, x):
        return self.prelu(self.bn(torch.cat([self.conv(x), F.max_pool2d(x, 2, 2)], 1)))


class EncoderBottleneck(nn.Module):
    def __init__(self, cin, cout, dropout, downsample=False, dilation=0, asymmetric=0):
        super().__init__()
        internal = cout // 4
        stride = 2 if downsample else 1
        self.downsample = downsample
        self.pad = cout - cin
        main = [nn.Conv2d(cin, internal, stride, stride=stride, bias=False), bn(internal), nn.PReLU(internal)]
        if asymmetric:
            p = (asymmetric - 1) // 2
            main += [nn.Conv2d(internal, internal, (1, asymmetric), padding=(0, p), bias=False),
                     nn.Conv2d(internal, internal, (asymmetric, 1), padding=(p, 0))]
        elif dilation:
            main += [nn.Conv2d(internal, internal, 3, padding=dilation, dilation=dilation)]
        else:
            main += [nn.Conv2d(internal, internal, 3, padding=1)]
        main += [bn(internal), nn.PReLU(internal),
                 nn.Conv2d(internal, cout, 1, bias=False), bn(cout), nn.Dropout2d(dropout)]
        self.main = nn.Sequential(*main)
        self.prelu = nn.PReLU(cout)

    def forward(self, x):
        indices = None
        other = x
        if self.downsample:
            other, indices = F.max_pool2d(x, 2, 2, return_indices=True)
        if self.pad:
            other = F.pad(other, (0, 0, 0, 0, 0, self.pad))        # zero channels after the input ones
        out = self.prelu(self.main(x) + other)
        return (out, indices) if self.downsample else out


class DecoderBottleneck(nn.Module):
    def __init__(self, cin, cout, upsample=False):
        super().__init__()
        internal = cout // 4
        self.upsample = upsample
        middle = (nn.ConvTranspose2d(internal, internal, 3, stride=2, padding=1, output_padding=1)
                  if upsample else nn.Conv2d(internal, internal, 3, padding=1))
        self.main = nn.Sequential(nn.Conv2d(cin, internal, 1, bias=False), bn(internal), nn.ReLU(inplace=True),
                                  middle, bn(internal), nn.ReLU(inplace=True),
                                  nn.Conv2d(internal, cout, 1, bias=False), bn(cout))
        self.other = (nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), bn(cout))
                      if cin != cout or upsample else nn.Identity())

    def forward(self, x, indices=None, size=None):
        other = self.other(x)
        if self.upsample:
            other = F.max_unpool2d(other, indices, 2, 2, output_size=size)
        return F.relu(self.main(x) + other)


@register_model('enet_orig')
class ENetOrig(nn.Module):
    """ENet following the authors' Torch code. Single output: logits at input size."""

    def __init__(self, num_classes: int = 1, in_channels: int = 3):
        super().__init__()
        self.initial = InitialBlock(in_channels, 16)
        self.bottleneck1_0 = EncoderBottleneck(16, 64, 0.01, downsample=True)
        self.stage1 = nn.Sequential(*[EncoderBottleneck(64, 64, 0.01) for _ in range(4)])
        self.bottleneck2_0 = EncoderBottleneck(64, 128, 0.1, downsample=True)
        pattern = [dict(), dict(dilation=2), dict(asymmetric=5), dict(dilation=4),
                   dict(), dict(dilation=8), dict(asymmetric=5), dict(dilation=16)]
        self.stage2 = nn.Sequential(*[EncoderBottleneck(128, 128, 0.1, **kw) for kw in pattern])
        self.stage3 = nn.Sequential(*[EncoderBottleneck(128, 128, 0.1, **kw) for kw in pattern])
        self.bottleneck4_0 = DecoderBottleneck(128, 64, upsample=True)
        self.stage4 = nn.Sequential(DecoderBottleneck(64, 64), DecoderBottleneck(64, 64))
        self.bottleneck5_0 = DecoderBottleneck(64, 16, upsample=True)
        self.stage5 = DecoderBottleneck(16, 16)
        self.fullconv = nn.ConvTranspose2d(16, num_classes, 2, stride=2)

    def forward(self, x):
        size = x.shape[-2:]
        x = self.initial(x)
        size1 = x.shape[-2:]
        x, indices1 = self.bottleneck1_0(x)
        x = self.stage1(x)
        size2 = x.shape[-2:]
        x, indices2 = self.bottleneck2_0(x)
        x = self.stage3(self.stage2(x))
        x = self.stage4(self.bottleneck4_0(x, indices2, size2))
        x = self.stage5(self.bottleneck5_0(x, indices1, size1))
        return self.fullconv(x, output_size=size)
