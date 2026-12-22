"""EDANet as published.

Reference:
    Lo, S.-Y., Hang, H.-M., Chan, S.-W., & Lin, J.-J. (2019).
    Efficient Dense Modules of Asymmetric Convolution for Real-Time Semantic Segmentation.
    ACM International Conference on Multimedia in Asia (MMAsia 2019). arXiv:1809.06323.

The authors did not release their code (https://github.com/shaoyuanlo/EDANet holds only
the layer table), so this file follows the paper and that table:

* Layer table (Fig. 2): downsampling 3 -> 15 and 15 -> 60; EDA block 1 = five modules with
  dilation 1, 1, 1, 2, 2; downsampling 260 -> 130; EDA block 2 = eight modules with
  dilation 2, 2, 4, 4, 8, 8, 16, 16; growth rate 40; a 1x1 projection to the classes and
  x8 bilinear interpolation.
* EDA module (Fig. 3a): 1x1 conv (W_in -> k), BN, ReLU, 3x1 conv, 1x3 conv, BN, ReLU,
  dilated 3x1 conv, dilated 1x3 conv, BN, ReLU, dropout, concatenation with the input.
* Downsampling block (Fig. 4, Sec. 3.2): the ENet initial block. If W_out > W_in, a 3x3
  stride-2 convolution with W_out - W_in maps is concatenated with 2x2 max pooling;
  otherwise it is a single 3x3 stride-2 convolution. Then BN and ReLU, the composite
  function of Sec. 3.2.
* Sec. 3.2: "a dropout layer with dropout rate 0.02 in each module".

The paper does not mention biases. Every convolution here is followed by BatchNorm,
either directly or through the next linear convolution, so the convolutions have none.
Only the projection layer has one.

Parameters: 686,698 with 19 classes and 678,580 with one class (the paper gives 0.68M).
Compute: 8.83 GMac at 512x1024 with 19 classes (the paper gives 8.97B Multi-Adds).
No pretrained weights are used; the paper also trains from scratch (Table 2,
"Pretrained: No").

The repo's earlier ``edanet`` (models/edanet.py) is a simplified variant. Its EDA module
lacks the 1x1 conv and one pair of asymmetric convolutions, its widths are
16/64/128, its dilation is 14 instead of 16 and its head is two layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model

GROWTH = 40
DROPOUT = 0.02


class DownsamplerBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = out_channels > in_channels
        conv_out = out_channels - in_channels if self.pool else out_channels
        self.conv = nn.Conv2d(in_channels, conv_out, 3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.conv(x)
        if self.pool:
            out = torch.cat([out, F.max_pool2d(x, 2, 2)], 1)
        return F.relu(self.bn(out))


class EDAModule(nn.Module):
    def __init__(self, in_channels: int, dilation: int, k: int = GROWTH, dropout: float = DROPOUT):
        super().__init__()
        d = dilation
        self.conv1x1 = nn.Conv2d(in_channels, k, 1, bias=False)
        self.bn0 = nn.BatchNorm2d(k)
        self.conv3x1_1 = nn.Conv2d(k, k, (3, 1), padding=(1, 0), bias=False)
        self.conv1x3_1 = nn.Conv2d(k, k, (1, 3), padding=(0, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(k)
        self.conv3x1_2 = nn.Conv2d(k, k, (3, 1), padding=(d, 0), dilation=(d, 1), bias=False)
        self.conv1x3_2 = nn.Conv2d(k, k, (1, 3), padding=(0, d), dilation=(1, d), bias=False)
        self.bn2 = nn.BatchNorm2d(k)
        self.dropout = nn.Dropout(dropout)     # the paper cites standard dropout (Srivastava et al.)

    def forward(self, x):
        out = F.relu(self.bn0(self.conv1x1(x)))
        out = F.relu(self.bn1(self.conv1x3_1(self.conv3x1_1(out))))
        out = F.relu(self.bn2(self.conv1x3_2(self.conv3x1_2(out))))
        return torch.cat([x, self.dropout(out)], 1)


@register_model('edanet_orig')
class EDANetOrig(nn.Module):
    """EDANet following the paper's layer table. Single output: logits at input size."""

    DILATIONS_1 = (1, 1, 1, 2, 2)
    DILATIONS_2 = (2, 2, 4, 4, 8, 8, 16, 16)

    def __init__(self, num_classes: int = 1, in_channels: int = 3):
        super().__init__()
        self.down1 = DownsamplerBlock(in_channels, 15)
        self.down2 = DownsamplerBlock(15, 60)
        self.eda1 = nn.Sequential(*[EDAModule(60 + GROWTH * i, d) for i, d in enumerate(self.DILATIONS_1)])
        width = 60 + GROWTH * len(self.DILATIONS_1)                    # 260
        self.down3 = DownsamplerBlock(width, 130)
        self.eda2 = nn.Sequential(*[EDAModule(130 + GROWTH * i, d) for i, d in enumerate(self.DILATIONS_2)])
        width = 130 + GROWTH * len(self.DILATIONS_2)                   # 450
        self.project = nn.Conv2d(width, num_classes, 1)

    def forward(self, x):
        size = x.shape[-2:]
        out = self.eda1(self.down2(self.down1(x)))
        out = self.project(self.eda2(self.down3(out)))
        return F.interpolate(out, size=size, mode='bilinear', align_corners=False)   # x8 bilinear
