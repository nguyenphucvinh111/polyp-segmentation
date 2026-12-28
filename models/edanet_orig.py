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
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = F.relu(self.bn0(self.conv1x1(x)))
        out = F.relu(self.bn1(self.conv1x3_1(self.conv3x1_1(out))))
        out = F.relu(self.bn2(self.conv1x3_2(self.conv3x1_2(out))))
        return torch.cat([x, self.dropout(out)], 1)

@register_model('edanet_orig')
class EDANetOrig(nn.Module):
    DILATIONS_1 = (1, 1, 1, 2, 2)
    DILATIONS_2 = (2, 2, 4, 4, 8, 8, 16, 16)

    def __init__(self, num_classes: int = 1, in_channels: int = 3):
        super().__init__()
        self.down1 = DownsamplerBlock(in_channels, 15)
        self.down2 = DownsamplerBlock(15, 60)
        self.eda1 = nn.Sequential(*[EDAModule(60 + GROWTH * i, d) for i, d in enumerate(self.DILATIONS_1)])
        width = 60 + GROWTH * len(self.DILATIONS_1)
        self.down3 = DownsamplerBlock(width, 130)
        self.eda2 = nn.Sequential(*[EDAModule(130 + GROWTH * i, d) for i, d in enumerate(self.DILATIONS_2)])
        width = 130 + GROWTH * len(self.DILATIONS_2)
        self.project = nn.Conv2d(width, num_classes, 1)

    def forward(self, x):
        size = x.shape[-2:]
        out = self.eda1(self.down2(self.down1(x)))
        out = self.project(self.eda2(self.down3(out)))
        return F.interpolate(out, size=size, mode='bilinear', align_corners=False)
