"""PolypPID v2: ImageNet-pretrained MobileNetV2 (cut at stride 32) with an error-driven PID decoder.

At each decoder stage, with detail features p and accumulated context i:
    P = p - i                      error, weighted by the previous coarser prediction
    I = i                          context accumulated from the deeper stages
    D = two-scale signed high-pass of p, weighted by the predicted boundary
The three terms are normalised separately, then combined with image-adaptive gains that sum to 3.
Decoding stops at stride 4. Outputs run from coarse to fine; the last one is the prediction.

Ablations (encoder, boundary branch, boundary loss and training recipe stay the same):
    polyppid_v2_unet      fusion by concatenation and convolution instead of P, I, D
    polyppid_v2_fixed     all gains fixed to 1
    polyppid_v2_no_p      without P
    polyppid_v2_no_i      without I and without the residual context path
    polyppid_v2_no_d      without D
    polyppid_v2_no_bgate  D is not weighted by the boundary map
    polyppid_v2_scratch   full model, encoder initialised at random
When a term is removed, the gains of the remaining n terms sum to n.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from models import register_model

SKIPS = (3, 6, 13)             # MobileNetV2 feature indices at strides 4, 8, 16
SKIP_CHANNELS = (24, 32, 96)
DEEP_CHANNELS = 160            # feature 14, stride 32


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def conv_bn(in_c, out_c, k=1, groups=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, padding=dilation * (k // 2), groups=groups, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))


def separable(in_c, out_c):
    return nn.Sequential(conv_bn(in_c, in_c, 3, groups=in_c), conv_bn(in_c, out_c))


class ContextBlock(nn.Module):
    """Dilated 5x5 depthwise branches plus a global-average branch."""

    def __init__(self, in_c, c):
        super().__init__()
        self.reduce = conv_bn(in_c, c)
        self.branches = nn.ModuleList([conv_bn(c, c, 5, groups=c, dilation=d) for d in (1, 2, 3)])
        self.globe = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.fuse = conv_bn(c, c)

    def forward(self, x):
        x = self.reduce(x)
        return x + self.fuse(sum(branch(x) for branch in self.branches) + self.globe(x))


class PIDFusion(nn.Module):
    """``terms`` lists the active terms; the defaults give the full model."""

    def __init__(self, c, terms='pid', adaptive=True, boundary_gate=True):
        super().__init__()
        self.terms, self.boundary_gate = terms, boundary_gate
        self.norms = nn.ModuleList([nn.GroupNorm(1, c) for _ in terms])
        self.gains = None
        if adaptive:
            self.gains = nn.Sequential(nn.Linear(len(terms) * c, 16), nn.ReLU(inplace=True),
                                       nn.Linear(16, len(terms)))
            nn.init.zeros_(self.gains[2].weight)      # training starts from equal gains
            nn.init.zeros_(self.gains[2].bias)
        self.fuse = nn.Sequential(separable(c, c), separable(c, c))

    def forward(self, p, i, coarse, boundary):
        size = p.shape[2:]
        i = resize(i, size)
        raw, weighted = {'i': i}, {'i': i}
        if 'p' in self.terms:
            raw['p'] = p - i
            weighted['p'] = raw['p'] * (.5 + resize(coarse, size).sigmoid())
        if 'd' in self.terms:
            local = F.avg_pool2d(p, 3, 1, 1, count_include_pad=False)
            raw['d'] = (p - local) + (local - F.avg_pool2d(p, 7, 1, 3, count_include_pad=False))
            weighted['d'] = raw['d'] * resize(boundary, size).sigmoid() if self.boundary_gate else raw['d']
        terms = [norm(weighted[t]) for norm, t in zip(self.norms, self.terms)]
        if self.gains is None:
            mixed = sum(terms)
        else:
            stats = torch.cat([raw[t].abs().mean((2, 3)) for t in self.terms], dim=1)
            k = len(terms) * self.gains(stats).softmax(dim=1)
            mixed = sum(k[:, n, None, None, None] * t for n, t in enumerate(terms))
        out = self.fuse(mixed)
        return i + out if 'i' in self.terms else out


class ConcatFusion(nn.Module):
    """U-Net style fusion used as the decoder baseline."""

    def __init__(self, c):
        super().__init__()
        self.fuse = nn.Sequential(separable(2 * c, c), separable(c, c))

    def forward(self, p, i, coarse, boundary):
        return self.fuse(torch.cat([p, resize(i, p.shape[2:])], dim=1))


@register_model('polyppid_v2')
class PolypPIDV2(nn.Module):
    def __init__(self, c=64, pretrained=True, fusion=PIDFusion, **fusion_args):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        self.encoder = mobilenet_v2(weights=weights).features[:15]
        self.lateral = nn.ModuleList([conv_bn(ch, c) for ch in SKIP_CHANNELS])
        self.context = ContextBlock(DEEP_CHANNELS, c)
        self.boundary = nn.Sequential(separable(2 * c, c // 2), nn.Conv2d(c // 2, 1, 1))
        self.stages = nn.ModuleList([fusion(c, **fusion_args) for _ in SKIPS])      # strides 4, 8, 16
        self.heads = nn.ModuleList([nn.Conv2d(c, 1, 1) for _ in range(4)])   # strides 4, 8, 16, 32

    def forward(self, x, return_aux=False):
        size, skips = x.shape[2:], []
        feat = x
        for n, layer in enumerate(self.encoder):
            feat = layer(feat)
            if n in SKIPS:
                skips.append(feat)
        skips = [proj(s) for proj, s in zip(self.lateral, skips)]
        i = self.context(feat)
        outputs = [self.heads[3](i)]
        boundary = self.boundary(torch.cat([skips[0], resize(i, skips[0].shape[2:])], dim=1))
        for n in (2, 1, 0):
            i = self.stages[n](skips[n], i, outputs[-1], boundary)
            outputs.append(self.heads[n](i))
        outputs = tuple(resize(o, size) for o in outputs)
        return (outputs, boundary) if return_aux else outputs


ABLATIONS = {
    'unet': dict(fusion=ConcatFusion),
    'fixed': dict(adaptive=False),
    'no_p': dict(terms='id'),
    'no_i': dict(terms='pd'),
    'no_d': dict(terms='pi'),
    'no_bgate': dict(boundary_gate=False),
    'scratch': dict(pretrained=False),
}


def _register(name, options):
    def build(**overrides):
        return PolypPIDV2(**{**options, **overrides})
    register_model(f'polyppid_v2_{name}')(build)


for _name, _options in ABLATIONS.items():
    _register(_name, _options)
