"""PolypZero: polyp segmentation below one million parameters, trained from random weights.

The shared recipe (Adam, lr 1e-4, no weight decay) moves every weight by about the
same small amount whatever its size.  A weight in front of BatchNorm only matters
through its direction, so a layer initialised with a large deviation hardly learns.
PolypZero therefore draws all such weights with one small deviation (``STD``); the
recipe itself is untouched.

One pyramid (1/4 ... 1/32, additive decoder, four supervised outputs) is built with
four ways of spending the parameter budget:

    ind   independent 3x3 kernels
    lk    7x7 depthwise + pointwise kernels
    bank  every 3x3 kernel is a learned mixture of eight kernels shared by all layers
    c8    every 3x3 kernel is used in eight orientations (45 degree steps)

``*_in`` variants first standardise each image by its own non-black pixels.
No pretrained weights are used anywhere.
"""

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model
from models.edanet import EDANet
from models.edanet_orig import EDANetOrig

STD = 0.003        # initial deviation of every weight that is followed by BatchNorm
HEAD_GAIN = 10.0   # output layers have no BatchNorm; the gain gives them the same relative step

CONFIGS = {
    'ind': dict(widths=(48, 64, 80, 96), depth=(1, 2, 2, 2)),
    'lk': dict(widths=(64, 128, 128, 128), depth=(2, 3, 3, 3)),
    'bank': dict(widths=(64, 112, 112, 112), depth=(1, 2, 3, 3)),
    'c8': dict(widths=(64, 128, 192, 256), depth=(1, 2, 3, 3)),
}


def small_(weight):
    return nn.init.normal_(weight, std=STD)


class ConvBN(nn.Sequential):
    """Independent kernels followed by BatchNorm."""

    def __init__(self, i, o, k=3, groups=1):
        super().__init__(nn.Conv2d(i, o, k, padding=k // 2, groups=groups, bias=False), nn.BatchNorm2d(o))
        small_(self[0].weight)


class SharedKernelConv(nn.Module):
    """Base of the layers whose kernel is assembled from fewer free parameters."""

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            kernel = self.kernel()
        return F.conv2d(x, kernel, padding=kernel.shape[-1] // 2)


class KernelBank(nn.Module):
    def __init__(self, width, templates=8):
        super().__init__()
        self.templates = nn.Parameter(small_(torch.empty(templates, width, width, 3, 3)))


class BankConv(SharedKernelConv):
    """Kernel = unit-norm mixture of the shared templates; narrower layers use a slice."""

    def __init__(self, bank, i, o):
        super().__init__()
        self.__dict__['bank'] = bank   # plain reference: the owner registers the parameters once
        self.i, self.o = i, o
        self.mix = nn.Parameter(small_(torch.empty(len(bank.templates))))
        self.bn = nn.BatchNorm2d(o)

    def kernel(self):
        return torch.einsum('k,koiyx->oiyx', F.normalize(self.mix, dim=0),
                            self.bank.templates[:, :self.o, :self.i])

    def forward(self, x):
        return self.bn(super().forward(x))


def orientation_tables():
    """Index tables of the eight 45-degree rotations acting on a 3x3 kernel.

    The centre is fixed and a rotation shifts the ring of eight neighbours, so 90 degree
    rotations are exact and the ones in between follow the pixel ring.
    ``relative[g, h]`` is the orientation of input h seen from output g;
    ``position[g, y]`` is the free weight found at pixel y of the kernel turned to g.
    """
    ring = [5, 2, 1, 0, 3, 6, 7, 8]    # flat pixel index at 0, 45, ..., 315 degrees
    turn = torch.arange(8)
    relative = (turn[None] - turn[:, None]) % 8
    position = torch.full((8, 9), 4)
    for g in range(8):
        for angle, pixel in enumerate(ring):
            position[g, pixel] = ring[(angle - g) % 8]
    return relative, position


class OrientedConv(SharedKernelConv):
    """Group convolution: ``channels // 8`` learned features, each in eight orientations."""

    def __init__(self, i, o, k=3, lift=False):
        super().__init__()
        relative, position = orientation_tables()
        if k == 1:
            position = torch.zeros(8, 1, dtype=torch.long)
        index = position[:, None] if lift else relative[..., None] * k * k + position[:, None]
        self.register_buffer('index', index, persistent=False)      # (out turn, in turn, pixel)
        self.k = k
        self.weight = nn.Parameter(small_(torch.empty(o // 8, i if lift else i // 8,
                                                      (1 if lift else 8) * k * k)))
        self.bn = nn.BatchNorm2d(o // 8)

    def kernel(self):
        w = self.weight[:, :, self.index]                           # (o, i, out turn, in turn, pixel)
        o, i, out_turn, in_turn, _ = w.shape
        return w.permute(0, 2, 1, 3, 4).reshape(o * out_turn, i * in_turn, self.k, self.k)

    def forward(self, x):
        x = super().forward(x)
        b, c, h, w = x.shape                                        # one mean and variance for all turns
        return self.bn(x.reshape(b, c // 8, 8 * h, w)).reshape(b, c, h, w)


def widen(x, channels):
    return F.pad(x, (0, 0, 0, 0, 0, channels - x.shape[1])) if channels > x.shape[1] else x


class Residual(nn.Module):
    """Two 3x3 layers with a parameter-free shortcut."""

    def __init__(self, conv, i, o):
        super().__init__()
        self.a, self.b, self.o = conv(i, o), conv(o, o), o

    def forward(self, x):
        y = self.b(F.relu(self.a(x), inplace=True))
        return F.relu(y + widen(x, self.o), inplace=True)


class LargeKernel(nn.Module):
    """7x7 depthwise layer, then a two-fold expansion."""

    def __init__(self, i, o):
        super().__init__()
        self.spatial, self.expand, self.reduce, self.o = ConvBN(i, i, 7, i), ConvBN(i, 2 * o, 1), ConvBN(2 * o, o, 1), o

    def forward(self, x):
        y = self.reduce(F.relu(self.expand(self.spatial(x)), inplace=True))
        return y + widen(x, self.o)


class Head(nn.Module):
    """One logit map.

    Orientations are summed, i.e. the eight weights of a feature are tied.  A mean would
    leave the logits eight times slower than those of an ordinary head under Adam.
    """

    def __init__(self, channels, turns):
        super().__init__()
        self.turns, self.conv = turns, nn.Conv2d(channels // turns, 1, 1)
        small_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x, size):
        if self.turns > 1:
            x = x.unflatten(1, (-1, self.turns)).sum(2)
        return F.interpolate(HEAD_GAIN * self.conv(x), size=size, mode='bilinear', align_corners=False)


class ImageNorm(nn.Module):
    """Standardise every image by the mean and deviation of its own non-black pixels."""

    def forward(self, x):
        inside = (x.amax(1, keepdim=True) > -1.6).float()           # ImageNet-normalised black is below -1.8
        count = inside.sum((2, 3), keepdim=True).clamp_min(1)
        mean = (x * inside).sum((2, 3), keepdim=True) / count
        var = ((x - mean).square() * inside).sum((2, 3), keepdim=True) / count
        return (x - mean) / (var + 0.01).sqrt()


class PolypZero(nn.Module):
    def __init__(self, kind='bank', input_norm=False, stem=(32, 48)):
        super().__init__()
        widths, depth = CONFIGS[kind]['widths'], CONFIGS[kind]['depth']
        self.input_norm = ImageNorm() if input_norm else nn.Identity()
        block, turns, lift = partial(Residual, ConvBN), 1, ConvBN
        conv, project = ConvBN, partial(ConvBN, k=1)
        if kind == 'lk':
            block = LargeKernel
        elif kind == 'bank':
            self.bank = KernelBank(max(widths))
            conv = project = partial(BankConv, self.bank)
            block = partial(Residual, conv)
        elif kind == 'c8':
            conv, project, turns = OrientedConv, partial(OrientedConv, k=1), 8
            block, lift = partial(Residual, conv), partial(OrientedConv, lift=True)

        self.stem = nn.ModuleList([lift(3, stem[0]), conv(stem[0], stem[1])])
        self.encoder, i = nn.ModuleList(), stem[1]
        for o, n in zip(widths, depth):
            self.encoder.append(nn.Sequential(*[block(i if j == 0 else o, o) for j in range(n)]))
            i = o
        steps = list(zip(widths[1:], widths[:-1]))
        self.project = nn.ModuleList([project(deep, shallow) for deep, shallow in steps])
        self.decoder = nn.ModuleList([block(shallow, shallow) for _, shallow in steps])
        self.heads = nn.ModuleList([Head(w, turns) for w in widths])

    def forward(self, x):
        size, x, skips = x.shape[-2:], self.input_norm(x), []
        for layer in self.stem:
            x = F.max_pool2d(F.relu(layer(x), inplace=True), 2)
        for level, blocks in enumerate(self.encoder):
            x = blocks(F.max_pool2d(x, 2) if level else x)
            skips.append(x)
        outputs = [self.heads[-1](x, size)] if self.training else []
        for level in reversed(range(len(self.decoder))):
            up = F.interpolate(self.project[level](x), size=skips[level].shape[-2:], mode='bilinear', align_corners=False)
            x = self.decoder[level](skips[level] + up)
            if self.training or level == 0:
                outputs.append(self.heads[level](x, size))
        return outputs if self.training else outputs[0]             # coarse to fine; the last one is the prediction

    @staticmethod
    def profiling_custom_ops():
        """THOP only sees nn.Conv2d; count the layers that build their own kernel."""
        def count(module, inputs, output):
            i = inputs[0].shape[1]
            k = getattr(module, 'k', 3)
            module.total_ops += torch.DoubleTensor([output.numel() * i * k * k])
        return {BankConv: count, OrientedConv: count}


for _kind in CONFIGS:
    register_model(f'polypzero_{_kind}')(partial(PolypZero, _kind))
    register_model(f'polypzero_{_kind}_in')(partial(PolypZero, _kind, input_norm=True))


def equalise(model, head):
    """PolypZero's initialisation on another network: small weights, a zero output bias."""
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            small_(layer.weight)
    nn.init.zeros_(head.bias)
    return model


@register_model('edanet_eq')
class EDANetEqualised(EDANetOrig):
    """Control: EDANet as published (``edanet_orig``) with PolypZero's initialisation and output gain.

    Each bias-free convolution of EDANet feeds a BatchNorm, directly or through the next
    linear convolution, so only the direction of its weights matters. The layers and
    their number of parameters are unchanged, so the gap to PolypZero is due to the
    architecture alone.
    """

    def __init__(self):
        super().__init__()
        equalise(self, self.project)

    def forward(self, x):
        return HEAD_GAIN * super().forward(x)


@register_model('edanet_eq_v1')
class EDANetEqualisedV1(EDANet):
    """The first control, built on the repo's simplified EDANet (models/edanet.py).

    It is kept only so that select_polypzero.py repeats the selection exactly as it was
    run; ``edanet_eq`` is the control to report.
    """

    def __init__(self):
        super().__init__()
        equalise(self, self.classifier[-1])

    def forward(self, x):
        return HEAD_GAIN * super().forward(x)
