import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model

WIDTHS = (8, 16, 24, 32, 48, 64)

def _upsample2(x):
    return F.interpolate(x, scale_factor=(2, 2), mode='bilinear', align_corners=True)

class DepthWiseConv2d(nn.Module):
    def __init__(self, dim_in, dim_out, kernel_size=3, padding=1, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(dim_in, dim_in, kernel_size, stride=stride, padding=padding,
                               dilation=dilation, groups=dim_in)
        self.norm_layer = nn.GroupNorm(4, dim_in)
        self.conv2 = nn.Conv2d(dim_in, dim_out, 1)

    def forward(self, x):
        return self.conv2(self.norm_layer(self.conv1(x)))

class SeparableConv(nn.Module):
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
    def __init__(self, in_chs, rd_ratio=0.25):
        super().__init__()
        rd_channels = round(in_chs * rd_ratio)
        self.conv_reduce = nn.Conv2d(in_chs, rd_channels, 1)
        self.conv_expand = nn.Conv2d(rd_channels, in_chs, 1)

    def forward(self, x):
        gate = self.conv_expand(F.relu(self.conv_reduce(x.mean((2, 3), keepdim=True))))
        return x * torch.sigmoid(gate)

class DCBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv1 = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return F.relu(self.conv3(x)) + F.relu(self.conv1(x))

class DSDCBlock(nn.Module):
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
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        self.conv = nn.Conv1d(1, 1, k, padding=(k - 1) // 2, bias=False)

    def forward(self, x):
        weights = self.conv(F.adaptive_avg_pool2d(x, 1).flatten(1).unsqueeze(1))
        return x * torch.sigmoid(weights).squeeze(1)[:, :, None, None]

class ResECA(nn.Module):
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
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor([0.5]))
        self.beta = nn.Parameter(torch.tensor([0.5]))
        t = math.floor(math.log2(channels) / 2 + 1 / 2)
        k = t + (1 - t % 2)
        self.conv1d = nn.Conv1d(1, 1, k, padding=k // 2)

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        mx = F.adaptive_max_pool2d(x, 1).flatten(1)
        mixed = 0.5 * (avg + mx) + self.alpha * avg + self.beta * mx
        return torch.sigmoid(self.conv1d(mixed.unsqueeze(1))).squeeze(1)[:, :, None, None]

class SpatialAttention(nn.Module):
    def __init__(self, channels, split=0.6):
        super().__init__()
        n = math.floor(split * channels)
        self.channels = channels
        self.c_important = n + n % 2
        self.c_other = channels - self.c_important
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.norm_active = nn.Sequential(nn.BatchNorm2d(1), nn.ReLU(), nn.Sigmoid())

    def _gate(self, features, scale):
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
    def __init__(self, n_channels):
        super().__init__()
        self.CA = ChannelAttention(n_channels)
        self.SA = SpatialAttention(n_channels)

    def forward(self, x):
        weights = self.CA(x)
        return F.relu(self.SA(weights * x, weights) + x)

def _init_weights(m):
    if isinstance(m, nn.Conv1d):
        m.weight.data.normal_(0, math.sqrt(2.0 / (m.kernel_size[0] * m.out_channels)))
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()

@register_model('dhrnet')
class DHRNet(nn.Module):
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
        for i, width in enumerate(c[:5], 1):
            setattr(self, f'ebn{i}', nn.GroupNorm(4, width))
        for i, width in enumerate(reversed(c[:5]), 1):
            setattr(self, f'dbn{i}', nn.GroupNorm(4, width))
        self.final = nn.Conv2d(c[0], num_classes, kernel_size=1)
        self.apply(_init_weights)

    def forward(self, x):
        encoders = (self.encoder1, self.encoder2, self.encoder3, self.encoder4, self.encoder5)
        norms = (self.ebn1, self.ebn2, self.ebn3, self.ebn4, self.ebn5)
        skips = []
        for encoder, norm in zip(encoders, norms):
            x = F.gelu(F.max_pool2d(norm(encoder(x)), 2, 2))
            skips.append(x)
        x = self.ca(F.gelu(self.encoder6(x)))
        x = F.gelu(self.dbn1(self.decoder1(x))) + skips[4]
        decoders = (self.decoder2, self.decoder3, self.decoder4, self.decoder5)
        norms = (self.dbn2, self.dbn3, self.dbn4, self.dbn5)
        for decoder, norm, skip in zip(decoders, norms, reversed(skips[:4])):
            x = F.gelu(_upsample2(norm(decoder(x)))) + skip
        return _upsample2(self.final(x))
