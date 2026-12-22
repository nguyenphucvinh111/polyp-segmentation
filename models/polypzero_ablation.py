"""Ablation variants of PolypZero (``polypzero_c8_in``).

The full model adds three proposed components to a plain residual pyramid with
multi-level deep supervision:

    RR-Conv   ring-rotated convolution. Every learned 3x3 kernel is applied in eight
              orientations, made by shifting its ring of eight outer pixels (exact for
              90 degree steps, along the pixel ring in between). The eight orientation
              channels of a feature share one BatchNorm, and every head sums them, so the
              predicted mask turns exactly with the image under 90 degree rotations.
    ACI       Adam-calibrated initialisation. Every weight starts with deviation 0.003 and
              the heads, which have no BatchNorm, multiply their logits by 10. Adam moves a
              weight by about the learning rate per step whatever its size, so under the
              shared recipe (lr 1e-4, 100 epochs) a small start lets the kernels turn far
              from their random direction.
    FoV-Std   field-of-view standardisation. Each image is standardised by the mean and
              deviation of its own pixels inside the endoscope's field of view, i.e. its
              non-black pixels.

``polypzero_abl_<name>`` is the full model with the change described in ``ABLATIONS``.
Everything else is the full model's: the pyramid, depths, decoder, heads, loss and
training recipe. No pretrained weights are used.

Every variant leaves torch's global random generator exactly where building
``polypzero_c8_in`` leaves it. For a given seed, train.py therefore feeds every variant
the same mini-batches, scales and augmentations as the full model. A variant whose
parameters have the full model's shapes also starts from the full model's initial
weights, apart from the weights its change redraws.
"""

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model
from models.polypzero import (CONFIGS, HEAD_GAIN, STD, ConvBN, Head, ImageNorm, OrientedConv, PolypZero,
                              Residual, SharedKernelConv)

FULL = dict(conv='c8', widths=CONFIGS['c8']['widths'], depth=CONFIGS['c8']['depth'], stem=(32, 48),
            image_norm='fov', init='aci', sigma=STD, gain=HEAD_GAIN, deep_supervision=True)

# Independent kernels on the full model's parameter budget. An independent layer has eight
# times the parameters of a ring-rotated layer of the same width, so every width is divided
# by sqrt(8) and rounded to a multiple of 4: 886,884 parameters, 1.5% more than the full model.
MATCHED_IND = dict(conv='ind', widths=(24, 44, 68, 92), stem=(12, 16))
# Four turns: a layer has twice the parameters of an eight-turn layer of the same width,
# so the widths are divided by sqrt(2) and rounded to a multiple of 4.
MATCHED_C4 = dict(conv='c4', widths=(44, 92, 136, 180), stem=(24, 32))
DEFAULT_INIT = dict(init='default', gain=1.0)

# name: (the change from the full model, the settings it changes)
ABLATIONS = {
    'full': ('none: identical to polypzero_c8_in', {}),
    # One proposed component removed.
    'no_rr': ('RR-Conv -> independent 3x3 kernels, widths / sqrt(8) (same parameter budget)', MATCHED_IND),
    'no_aci': ('ACI -> PyTorch default initialisation and no head gain', DEFAULT_INIT),
    'no_fov': ('FoV-Std -> none (the network gets the ImageNet-normalised image)', dict(image_norm='none')),
    # The alternative a reviewer would try first, one per component.
    'c4': ('8 orientations -> 4 (exact 90 degree steps), widths / sqrt(2) (same budget)', MATCHED_C4),
    'global_std': ('FoV-Std -> standardisation over all pixels, black border included', dict(image_norm='global')),
    'no_rr_wide': ('RR-Conv -> independent 3x3 kernels at the full widths (same compute, 8x parameters)',
                   dict(conv='ind')),
    # The constants of ACI, and the deep supervision.
    'sigma_1e-3': ('ACI deviation 0.003 -> 0.001', dict(sigma=1e-3)),
    'sigma_1e-2': ('ACI deviation 0.003 -> 0.01', dict(sigma=1e-2)),
    'gain_1': ('ACI head gain 10 -> 1', dict(gain=1.0)),
    'no_ds': ('deep supervision -> only the final map is supervised', dict(deep_supervision=False)),
    # The rest of the 2 x 2 x 2 design over RR-Conv, ACI and FoV-Std.
    'plain': ('none of the three components', dict(MATCHED_IND, **DEFAULT_INIT, image_norm='none')),
    'rr_only': ('RR-Conv only', dict(DEFAULT_INIT, image_norm='none')),
    'aci_only': ('ACI only', dict(MATCHED_IND, image_norm='none')),
    'fov_only': ('FoV-Std only', dict(MATCHED_IND, **DEFAULT_INIT)),
}

# (RR-Conv, ACI, FoV-Std) of each cell of the 2 x 2 x 2 design.
FACTORIAL = {
    'plain': (0, 0, 0), 'fov_only': (0, 0, 1), 'aci_only': (0, 1, 0), 'no_rr': (0, 1, 1),
    'rr_only': (1, 0, 0), 'no_aci': (1, 0, 1), 'no_fov': (1, 1, 0), 'full': (1, 1, 1),
}


def config(name):
    """Every setting of an ablation variant."""
    return {**FULL, **ABLATIONS[name][1]}


def ring_tables(turns):
    """Index tables of ``turns`` rotations, each shifting the 3x3 ring by ``8 // turns`` pixels.

    Eight turns give models.polypzero.orientation_tables; four give the exact 90 degree turns.
    """
    ring = [5, 2, 1, 0, 3, 6, 7, 8]    # flat pixel index at 0, 45, ..., 315 degrees
    step = 8 // turns
    turn = torch.arange(turns)
    relative = (turn[None] - turn[:, None]) % turns
    position = torch.full((turns, 9), 4)
    for g in range(turns):
        for angle, pixel in enumerate(ring):
            position[g, pixel] = ring[(angle - g * step) % 8]
    return relative, position


class RingConv(SharedKernelConv):
    """OrientedConv with ``turns`` orientations (four here); eight turns give OrientedConv."""

    def __init__(self, i, o, k=3, lift=False, turns=4):
        super().__init__()
        relative, position = ring_tables(turns)
        if k == 1:
            position = torch.zeros(turns, 1, dtype=torch.long)
        index = position[:, None] if lift else relative[..., None] * k * k + position[:, None]
        self.register_buffer('index', index, persistent=False)      # (out turn, in turn, pixel)
        self.k, self.turns = k, turns
        self.weight = nn.Parameter(nn.init.normal_(torch.empty(o // turns, i if lift else i // turns,
                                                               (1 if lift else turns) * k * k), std=STD))
        self.bn = nn.BatchNorm2d(o // turns)

    def kernel(self):
        w = self.weight[:, :, self.index]                           # (o, i, out turn, in turn, pixel)
        o, i, out_turn, in_turn, _ = w.shape
        return w.permute(0, 2, 1, 3, 4).reshape(o * out_turn, i * in_turn, self.k, self.k)

    def forward(self, x):
        x = super().forward(x)
        b, c, h, w = x.shape                                        # one mean and variance for all turns
        return self.bn(x.reshape(b, c // self.turns, self.turns * h, w)).reshape(b, c, h, w)


class GlobalImageNorm(nn.Module):
    """ImageNorm with every pixel counted, the black border included."""

    def forward(self, x):
        mean = x.mean((2, 3), keepdim=True)
        var = (x - mean).square().mean((2, 3), keepdim=True)
        return (x - mean) / (var + 0.01).sqrt()


class GainHead(Head):
    """polypzero.Head with its output gain as a setting (HEAD_GAIN in the full model)."""

    def __init__(self, channels, turns, gain=HEAD_GAIN):
        super().__init__(channels, turns)
        self.gain = gain

    def forward(self, x, size):
        if self.turns > 1:
            x = x.unflatten(1, (-1, self.turns)).sum(2)
        return F.interpolate(self.gain * self.conv(x), size=size, mode='bilinear', align_corners=False)


def named_kernels(model):
    """(name, weight, fan-in) of every learned kernel of a PolypZero network.

    The fan-in is that of the ordinary convolution the layer amounts to: a ring-rotated
    layer is its expanded kernel, and a head is a 1x1 convolution over all orientation
    channels with its weights tied across orientations.
    """
    turns_of_head = {layer.conv: layer.turns for layer in model.modules() if isinstance(layer, Head)}
    for name, layer in model.named_modules():
        if isinstance(layer, (OrientedConv, RingConv)):
            lifted = layer.weight.shape[2] == layer.k * layer.k
            channels = layer.weight.shape[1] * (1 if lifted else getattr(layer, 'turns', 8))
            yield f'{name}.weight', layer.weight, channels * layer.k * layer.k
        elif isinstance(layer, nn.Conv2d):
            yield f'{name}.weight', layer.weight, layer.weight[0].numel() * turns_of_head.get(layer, 1)


class PolypZeroAblation(nn.Module):
    """The PolypZero pyramid with each component switchable; see ``ABLATIONS``."""

    strict_checkpoint_loading = True

    def __init__(self, variant='full'):
        super().__init__()
        self.variant, self.cfg = variant, config(variant)
        self.checkpoint_architecture = f'polypzero_ablation.v1.{variant}'
        state = torch.get_rng_state()
        self._build(self.cfg)
        self._initialise(self.cfg)
        torch.set_rng_state(state)
        PolypZero('c8', input_norm=True)    # move the generator exactly as building the full model does

    def _build(self, cfg):
        self.input_norm = {'fov': ImageNorm, 'global': GlobalImageNorm, 'none': nn.Identity}[cfg['image_norm']]()
        if cfg['conv'] == 'c8':
            conv, project, lift, turns = OrientedConv, partial(OrientedConv, k=1), partial(OrientedConv, lift=True), 8
        elif cfg['conv'] == 'c4':
            conv, turns = partial(RingConv, turns=4), 4
            project, lift = partial(RingConv, k=1, turns=4), partial(RingConv, lift=True, turns=4)
        else:
            conv, project, lift, turns = ConvBN, partial(ConvBN, k=1), ConvBN, 1
        block = partial(Residual, conv)
        widths, depth, stem = cfg['widths'], cfg['depth'], cfg['stem']

        self.stem = nn.ModuleList([lift(3, stem[0]), conv(stem[0], stem[1])])
        self.encoder, i = nn.ModuleList(), stem[1]
        for o, n in zip(widths, depth):
            self.encoder.append(nn.Sequential(*[block(i if j == 0 else o, o) for j in range(n)]))
            i = o
        steps = list(zip(widths[1:], widths[:-1]))
        self.project = nn.ModuleList([project(deep, shallow) for deep, shallow in steps])
        self.decoder = nn.ModuleList([block(shallow, shallow) for _, shallow in steps])
        heads = [GainHead(w, turns, cfg['gain']) for w in widths]
        self.deep_supervision = cfg['deep_supervision']
        # Without deep supervision only the final head is kept. The heads are built last,
        # so dropping the side heads leaves every other initial weight as in the full model.
        self.heads = nn.ModuleList(heads if self.deep_supervision else heads[:1])

    @torch.no_grad()
    def _initialise(self, cfg):
        if cfg['init'] == 'default':
            # PyTorch's default for nn.Conv2d, U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for the weights
            # and the bias, with the fan-in of the convolution each layer amounts to.
            for _, weight, fan_in in named_kernels(self):
                weight.uniform_(-fan_in ** -.5, fan_in ** -.5)
            for head in self.heads:
                bound = (head.conv.in_channels * head.turns) ** -.5
                head.conv.bias.uniform_(-bound, bound)
        elif cfg['sigma'] != STD:
            # Every kernel of the full model is drawn with deviation STD: rescale that draw.
            for _, weight, _ in named_kernels(self):
                weight.mul_(cfg['sigma'] / STD)

    def forward(self, x):
        size, x, skips = x.shape[-2:], self.input_norm(x), []
        for layer in self.stem:
            x = F.max_pool2d(F.relu(layer(x), inplace=True), 2)
        for level, blocks in enumerate(self.encoder):
            x = blocks(F.max_pool2d(x, 2) if level else x)
            skips.append(x)
        side = self.training and self.deep_supervision
        outputs = [self.heads[-1](x, size)] if side else []
        for level in reversed(range(len(self.decoder))):
            up = F.interpolate(self.project[level](x), size=skips[level].shape[-2:], mode='bilinear', align_corners=False)
            x = self.decoder[level](skips[level] + up)
            if side or level == 0:
                outputs.append(self.heads[level](x, size))
        return outputs if side else outputs[0]                      # coarse to fine; the last one is the prediction

    @staticmethod
    def profiling_custom_ops():
        """THOP only sees nn.Conv2d; count the layers that build their own kernel."""
        def count(module, inputs, output):
            module.total_ops += torch.DoubleTensor([output.numel() * inputs[0].shape[1] * module.k * module.k])
        return {OrientedConv: count, RingConv: count}


for _name in ABLATIONS:
    register_model(f'polypzero_abl_{_name}')(partial(PolypZeroAblation, _name))
