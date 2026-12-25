"""DHR-Net, re-implemented from the authors' released network.

Reference:
    Yang, Y., Huang, H., Zhang, G., Sun, H., Li, Z., & Chen, H. (2026).
    DHR-Net: An ultra-lightweight U-Net based on efficient convolutional attention for
    medical image segmentation. Displays 93, 103425. https://doi.org/10.1016/j.displa.2026.103425
    Authors' code: https://github.com/Phil-y/DHR-Net (DHR_Net.py, commit 99ea02b)

The authors' repository has no licence file, so this file is written for this repository
(see THIRD_PARTY_NOTICES.md). It reproduces the layer structure, the layer names, the default
widths (8, 16, 24, 32, 48, 64) and the weight initialisation of DHR_Net.py at commit 99ea02b;
with the same names, a state dict of the authors' network loads unchanged.

Network (input side H, a multiple of 32):

* encoder1: 3x3 conv. encoder2: DW conv. encoder3, encoder4: DSDC blocks. encoder5, encoder6:
  DW conv followed by an HA block. encoder1-5 are each followed by GroupNorm (4 groups), 2x2 max
  pooling and GELU, and their outputs t1-t5 (H/2 ... H/32) are kept; encoder6 is followed by GELU
  only, so the bottleneck works at H/32.
* Bottleneck: ResECA.
* decoder1, decoder2: HA block, then DW conv. decoder3, decoder4: DSDC blocks. decoder5: DW conv.
  Each is followed by GroupNorm, bilinear upsampling by 2 (align_corners=True; none after decoder1)
  and GELU, and then t5, t4, t3, t2, t1 are added in turn.
* final: 1x1 conv to the classes, then bilinear upsampling by 2 to the input size.

Blocks:

* DW (``DepthWiseConv2d``): depthwise k x k conv with bias, GroupNorm (4 groups), 1x1 conv with bias.
* DSDC: BN, 1x1 conv, timm's DepthwiseSeparableConv (3x3 depthwise conv without bias, BN, GELU,
  1x1 conv without bias, BN), timm's SqueezeExcite (reduction 0.25 rounded, ReLU, sigmoid gate) and
  a 1x1 conv, added to a 1x1 shortcut conv; then a dual-convolution block, relu(3x3) + relu(1x1).
* HA: channel attention, sigmoid(conv1d(0.5 (avg + max) + alpha avg + beta max)) over the
  globally pooled channels, with alpha = beta = 0.5 learned; then spatial attention, which splits
  the reweighted channels into the top 60% by channel weight (rounded to an even number) and the
  rest and gates each group by sigmoid(relu(BN(7x7 conv([mean, max] over channels)))), with one
  conv and one BN shared by the two groups; then a residual connection and ReLU.
* ResECA: DW 3x3, BN, ReLU, DW 3x3, BN on one branch and DW 1x1, BN, ECA on the other, added, ReLU.

Initialisation as in the authors' code: Conv2d weights N(0, 2 / (k*k*out_channels/groups)) with
zero bias; Conv1d weights N(0, 2 / (k*out_channels)) with PyTorch's default bias; norm layers and
alpha, beta at their defaults. Modules are created in the authors' order.

Changes:

* ``forward`` returns logits. The authors' network returns sigmoid(logits); the shared
  structure_loss and the evaluator apply the sigmoid themselves.
* timm's DepthwiseSeparableConv and SqueezeExcite are written out here with the same layers, names
  and defaults, so the model does not need timm (the authors' code imports
  ``timm.models.efficientnet_blocks``, which timm 1.0.32 does not provide; their requirements pin
  timm 0.4.12). Drop path is 0 in the authors' network and is left out.
* The ``thop`` profiling comment block is not reproduced.

Parameters: 65,156 with one class. THOP, which the authors' profiling comment uses, has no rule
for GroupNorm and does not count the two scalars of each channel attention; it counts 63,820,
and the comment prints "Params : 0.06" and "GFLOPs :0.06" (THOP's MACs) at 224x224. The comment
above the class in DHR_Net.py lists 0.20M for the same widths, which this code does not reach.
The authors' code loads no pretrained weights.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model

WIDTHS = (8, 16, 24, 32, 48, 64)


def _upsample2(x):
    return F.interpolate(x, scale_factor=(2, 2), mode='bilinear', align_corners=True)


class DepthWiseConv2d(nn.Module):
    """Depthwise k x k convolution, GroupNorm with 4 groups and a pointwise convolution."""

    def __init__(self, dim_in, dim_out, kernel_size=3, padding=1, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(dim_in, dim_in, kernel_size, stride=stride, padding=padding,
                               dilation=dilation, groups=dim_in)
        self.norm_layer = nn.GroupNorm(4, dim_in)
        self.conv2 = nn.Conv2d(dim_in, dim_out, 1)

    def forward(self, x):
        return self.conv2(self.norm_layer(self.conv1(x)))


class SeparableConv(nn.Module):
    """timm's DepthwiseSeparableConv with the arguments DHR-Net passes (GELU, BatchNorm, stride 1).

    3x3 depthwise conv without bias, BN, GELU, 1x1 conv without bias, BN; the input is added back
    only when the widths are equal, as in timm (never with the default widths).
    """

    def __init__(self, in_chs, out_chs):
        super().__init__()
        self.conv_dw = nn.Conv2d(in_chs, in_chs, 3, padding=1, groups=in_chs, bias=False)
        self.bn1 = nn.BatchNorm2d(in_chs)
        self.conv_pw = nn.Conv2d(in_chs, out_chs, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_chs)
        self.has_skip = in_chs == out_chs

    def forward(self, x):
        y = self.bn2(self.conv_pw(F.gelu(self.bn1(self.conv_dw(x)))))
        return y + x if self.has_skip else y


class SqueezeExcite(nn.Module):
    """timm's SqueezeExcite: global mean, 1x1 conv to round(ratio * channels), ReLU, 1x1 conv, sigmoid gate."""

    def __init__(self, in_chs, rd_ratio=0.25):
        super().__init__()
        rd_channels = round(in_chs * rd_ratio)
        self.conv_reduce = nn.Conv2d(in_chs, rd_channels, 1)
        self.conv_expand = nn.Conv2d(rd_channels, in_chs, 1)

    def forward(self, x):
        gate = self.conv_expand(F.relu(self.conv_reduce(x.mean((2, 3), keepdim=True))))
        return x * torch.sigmoid(gate)


class DCBlock(nn.Module):
    """Dual convolution: relu(3x3 conv) + relu(1x1 conv), both with bias."""

    def __init__(self, channels):
        super().__init__()
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv1 = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return F.relu(self.conv3(x)) + F.relu(self.conv1(x))


class DSDCBlock(nn.Module):
    """Depthwise-separable branch with squeeze-excitation and a 1x1 shortcut, then a DCBlock."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.main_path = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, 1),
            SeparableConv(in_channels, out_channels),
            SqueezeExcite(out_channels, rd_ratio=0.25),
            nn.Conv2d(out_channels, out_channels, 1),
        )
        self.dc = DCBlock(out_channels)
        self.skip_path = (nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels
                          else nn.Identity())

    def forward(self, x):
        return self.dc(self.main_path(x) + self.skip_path(x))


class ECALayer(nn.Module):
    """Efficient channel attention: a 1D convolution across the pooled channels, sigmoid gate."""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        self.conv = nn.Conv1d(1, 1, k, padding=(k - 1) // 2, bias=False)

    def forward(self, x):
        weights = self.conv(F.adaptive_avg_pool2d(x, 1).flatten(1).unsqueeze(1))   # b, 1, c
        return x * torch.sigmoid(weights).squeeze(1)[:, :, None, None]


class ResECA(nn.Module):
    """Residual block of two DW convolutions; the shortcut is a DW 1x1 convolution with ECA."""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = DepthWiseConv2d(in_c, out_c, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = DepthWiseConv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv3 = DepthWiseConv2d(in_c, out_c, kernel_size=1, padding=0)
        self.bn3 = nn.BatchNorm2d(out_c)
        self.eca = ECALayer(out_c)

    def forward(self, x):
        main = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        shortcut = self.eca(self.bn3(self.conv3(x)))
        return F.relu(main + shortcut)


class ChannelAttention(nn.Module):
    """Channel weights from average and max pooling mixed by two learned scalars (returned, not applied)."""

    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor([0.5]))
        self.beta = nn.Parameter(torch.tensor([0.5]))
        t = math.floor(math.log2(channels) / 2 + 1 / 2)
        k = t + (1 - t % 2)                      # the next odd number
        self.conv1d = nn.Conv1d(1, 1, k, padding=k // 2)

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        mx = F.adaptive_max_pool2d(x, 1).flatten(1)
        mixed = 0.5 * (avg + mx) + self.alpha * avg + self.beta * mx           # b, c
        return torch.sigmoid(self.conv1d(mixed.unsqueeze(1))).squeeze(1)[:, :, None, None]


class SpatialAttention(nn.Module):
    """Spatial gates computed separately for the important and the other channels."""

    def __init__(self, channels, split=0.6):
        super().__init__()
        n = math.floor(split * channels)
        self.channels = channels
        self.c_important = n + n % 2             # rounded up to an even number
        self.c_other = channels - self.c_important
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.norm_active = nn.Sequential(nn.BatchNorm2d(1), nn.ReLU(), nn.Sigmoid())

    def _gate(self, features, scale):
        # The masked channels are zero: the mean over all channels is rescaled to the group's mean.
        mean = features.mean(dim=1, keepdim=True) * scale
        peak = torch.max(features, dim=1, keepdim=True)[0]
        return features * self.norm_active(self.conv(torch.cat([mean, peak], dim=1)))

    def forward(self, x, channel_weights):
        top = torch.topk(channel_weights, self.c_important, dim=1)[1]
        important = torch.zeros_like(channel_weights).scatter(1, top, 1)
        other = torch.ones_like(channel_weights).scatter(1, top, 0)
        return (self._gate(important * x, self.channels / self.c_important)
                + self._gate(other * x, self.channels / self.c_other))


class HABlock(nn.Module):
    """Channel attention, then spatial attention on the reweighted features; residual and ReLU."""

    def __init__(self, n_channels):
        super().__init__()
        self.CA = ChannelAttention(n_channels)
        self.SA = SpatialAttention(n_channels)

    def forward(self, x):
        weights = self.CA(x)
        return F.relu(self.SA(weights * x, weights) + x)


def _init_weights(m):
    """The authors' initialisation (there are no Linear layers in this network)."""
    if isinstance(m, nn.Conv1d):
        m.weight.data.normal_(0, math.sqrt(2.0 / (m.kernel_size[0] * m.out_channels)))
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()


@register_model('dhrnet')
class DHRNet(nn.Module):
    """DHR-Net. Returns logits at the input size; the input side must be a multiple of 32."""

    def __init__(self, num_classes: int = 1, in_channels: int = 3, channels=WIDTHS):
        super().__init__()
        c = list(channels)
        self.encoder1 = nn.Sequential(nn.Conv2d(in_channels, c[0], 3, stride=1, padding=1))
        self.encoder2 = nn.Sequential(DepthWiseConv2d(c[0], c[1], 3, stride=1, padding=1))
        self.encoder3 = nn.Sequential(DSDCBlock(c[1], c[2]))
        self.encoder4 = nn.Sequential(DSDCBlock(c[2], c[3]))
        self.encoder5 = nn.Sequential(DepthWiseConv2d(c[3], c[4], 3, stride=1, padding=1), HABlock(c[4]))
        self.encoder6 = nn.Sequential(DepthWiseConv2d(c[4], c[5], 3, stride=1, padding=1), HABlock(c[5]))
        self.ca = ResECA(c[5], c[5])
        self.decoder1 = nn.Sequential(HABlock(c[5]), DepthWiseConv2d(c[5], c[4], 3, stride=1, padding=1))
        self.decoder2 = nn.Sequential(HABlock(c[4]), DepthWiseConv2d(c[4], c[3], 3, stride=1, padding=1))
        self.decoder3 = nn.Sequential(DSDCBlock(c[3], c[2]))
        self.decoder4 = nn.Sequential(DSDCBlock(c[2], c[1]))
        self.decoder5 = nn.Sequential(DepthWiseConv2d(c[1], c[0], 3, stride=1, padding=1))
        for i, width in enumerate(c[:5], 1):                 # after encoder1 ... encoder5
            setattr(self, f'ebn{i}', nn.GroupNorm(4, width))
        for i, width in enumerate(reversed(c[:5]), 1):       # after decoder1 ... decoder5
            setattr(self, f'dbn{i}', nn.GroupNorm(4, width))
        self.final = nn.Conv2d(c[0], num_classes, kernel_size=1)
        self.apply(_init_weights)

    def forward(self, x):
        encoders = (self.encoder1, self.encoder2, self.encoder3, self.encoder4, self.encoder5)
        norms = (self.ebn1, self.ebn2, self.ebn3, self.ebn4, self.ebn5)
        skips = []
        for encoder, norm in zip(encoders, norms):
            x = F.gelu(F.max_pool2d(norm(encoder(x)), 2, 2))
            skips.append(x)                                  # H/2, H/4, H/8, H/16, H/32
        x = self.ca(F.gelu(self.encoder6(x)))
        x = F.gelu(self.dbn1(self.decoder1(x))) + skips[4]
        decoders = (self.decoder2, self.decoder3, self.decoder4, self.decoder5)
        norms = (self.dbn2, self.dbn3, self.dbn4, self.dbn5)
        for decoder, norm, skip in zip(decoders, norms, reversed(skips[:4])):
            x = F.gelu(_upsample2(norm(decoder(x)))) + skip
        return _upsample2(self.final(x))
