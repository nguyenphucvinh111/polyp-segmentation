"""TinyU-Net as in the official code.

Reference:
    Chen, J., Chen, R., Wang, W., Cheng, J., Zhang, L., & Chen, L. (2024).
    TinyU-Net: Lighter Yet Better U-Net with Cascaded Multi-receptive Fields.
    MICCAI 2024, LNCS 15009, pp. 626-635. https://doi.org/10.1007/978-3-031-72114-4_60
    Official code: https://github.com/ChenJunren-Lab/TinyU-Net

Adapted from TinyU-Net.py of the official code (commit 1fd568b), which is under the MIT
License (see THIRD_PARTY_NOTICES.md and licenses/TinyU-Net-LICENSE). The architecture,
the module names, the BN settings (eps 1e-3, momentum 0.03), the bicubic upsampling and
PyTorch's default initialisation are unchanged. Changes:

* ``num_classes`` defaults to 1: the binary polyp mask is trained with the shared
  structure_loss on one logit map. The official default is 2 (softmax over lesion and
  background, cross-entropy + Dice).
* The ``__main__`` profiling block and its thop and torchsummary imports are removed.

As in the official code, the CMRF shortcut is active only when the input and output
widths are equal, which never happens in this network, and the encoder has no separate
bottleneck: decoder4 upsamples the pooled output of encoder4. The input side must be a
multiple of 16.

Parameters: 481,170 with two classes (the paper gives 0.48M); 481,105 with one class.
Compute at 256x256 with two classes: 1.663 GMac with thop, which the official script
doubles to 3.33 GFLOPs, the value in the paper's Table 1.
No pretrained weights are used; the paper does not mention any.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model


def autopad(k, p=None, d=1):
    """Padding that keeps the size for kernel k, padding p and dilation d."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Convolution, BN and GELU (args ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.GELU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03, affine=True, track_running_stats=True)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(Conv):
    """Depth-wise convolution."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class CMRF(nn.Module):
    """Cascade Multi-Receptive Fields module (ch_in, ch_out, number, shortcut, groups, expansion)."""

    def __init__(self, c1, c2, N=8, shortcut=True, g=1, e=0.5):
        super().__init__()
        self.N = N
        self.c = int(c2 * e / self.N)
        self.add = shortcut and c1 == c2
        self.pwconv1 = Conv(c1, c2 // self.N, 1, 1)
        self.pwconv2 = Conv(c2 // 2, c2, 1, 1)
        self.m = nn.ModuleList(DWConv(self.c, self.c, k=3, act=False) for _ in range(N - 1))

    def forward(self, x):
        x_residual = x
        x = self.pwconv1(x)
        x = [x[:, 0::2, :, :], x[:, 1::2, :, :]]
        x.extend(m(x[-1]) for m in self.m)
        x[0] = x[0] + x[1]
        x.pop(1)
        y = self.pwconv2(torch.cat(x, dim=1))
        return x_residual + y if self.add else y


class UNetEncoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.cmrf = CMRF(in_channels, out_channels)
        self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.cmrf(x)
        return self.downsample(x), x


class UNetDecoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.cmrf = CMRF(in_channels, out_channels)
        self.upsample = F.interpolate

    def forward(self, x, skip_connection):
        x = self.upsample(x, scale_factor=2, mode='bicubic', align_corners=False)
        x = torch.cat([x, skip_connection], dim=1)
        return self.cmrf(x)


@register_model('tinyunet')
class TinyUNet(nn.Module):
    """TinyU-Net. Returns logits at the input size."""

    def __init__(self, num_classes: int = 1, in_channels: int = 3):
        super().__init__()
        in_filters = [192, 384, 768, 1024]
        out_filters = [64, 128, 256, 512]

        self.encoder1 = UNetEncoder(in_channels, 64)
        self.encoder2 = UNetEncoder(64, 128)
        self.encoder3 = UNetEncoder(128, 256)
        self.encoder4 = UNetEncoder(256, 512)

        self.decoder4 = UNetDecoder(in_filters[3], out_filters[3])
        self.decoder3 = UNetDecoder(in_filters[2], out_filters[2])
        self.decoder2 = UNetDecoder(in_filters[1], out_filters[1])
        self.decoder1 = UNetDecoder(in_filters[0], out_filters[0])
        self.final_conv = nn.Conv2d(out_filters[0], num_classes, kernel_size=1)

    def forward(self, x):
        x, skip1 = self.encoder1(x)
        x, skip2 = self.encoder2(x)
        x, skip3 = self.encoder3(x)
        x, skip4 = self.encoder4(x)

        x = self.decoder4(x, skip4)
        x = self.decoder3(x, skip3)
        x = self.decoder2(x, skip2)
        x = self.decoder1(x, skip1)
        return self.final_conv(x)
