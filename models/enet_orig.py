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
            other = F.pad(other, (0, 0, 0, 0, 0, self.pad))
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
