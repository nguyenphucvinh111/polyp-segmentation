from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model
from models.polyporient import (CONFIGS, HEAD_GAIN, STD, ConvBN, Head, ImageNorm, OrientedConv, PolypOrient,
                              Residual, SharedKernelConv)

FULL = dict(conv='c8', widths=CONFIGS['c8']['widths'], depth=CONFIGS['c8']['depth'], stem=(32, 48),
            image_norm='fov', init='aci', sigma=STD, gain=HEAD_GAIN, deep_supervision=True)

MATCHED_IND = dict(conv='ind', widths=(24, 44, 68, 92), stem=(12, 16))
MATCHED_C4 = dict(conv='c4', widths=(44, 92, 136, 180), stem=(24, 32))
MATCHED_C2 = dict(conv='c2', widths=(32, 64, 96, 128), stem=(16, 24))
DEFAULT_INIT = dict(init='default', gain=1.0)

ABLATIONS = {
    'full': ('none: identical to polyporient', {}),
    'no_rr': ('RR-Conv -> independent 3x3 kernels, widths / sqrt(8) (same parameter budget)', MATCHED_IND),
    'no_aci': ('ACI -> PyTorch default initialisation and no head gain', DEFAULT_INIT),
    'no_fov': ('FoV-Std -> none (the network gets the ImageNet-normalised image)', dict(image_norm='none')),
    'c4': ('8 orientations -> 4 (exact 90 degree steps), widths / sqrt(2) (same budget)', MATCHED_C4),
    'global_std': ('FoV-Std -> standardisation over all pixels, black border included', dict(image_norm='global')),
    'no_rr_wide': ('RR-Conv -> independent 3x3 kernels at the full widths (same compute, 8x parameters)',
                   dict(conv='ind')),
    'c2': ('8 orientations -> 2 (exact 180 degree steps), widths / 2 (same budget)', MATCHED_C2),
    'c4_wide': ('8 orientations -> 4 at the full widths (same compute, 2x parameters)', dict(conv='c4')),
    'c2_wide': ('8 orientations -> 2 at the full widths (same compute, 4x parameters)', dict(conv='c2')),
    'aci_gain1': ('ACI kept, head gain 10 -> 1', dict(gain=1.0)),
    'default_gain10': ('ACI -> PyTorch default initialisation, head gain 10 kept', dict(init='default')),
    'sigma_0p001': ('ACI standard deviation 0.003 -> 0.001', dict(sigma=0.001)),
    'sigma_0p01': ('ACI standard deviation 0.003 -> 0.01', dict(sigma=0.01)),
    'perm': ('ring of the 8 border taps -> a fixed scrambled 8-cycle (same parameters, compute and sharing, '
             'but the 8 copies of a kernel are no longer rotations of each other)', dict(conv='perm')),
}

# Border taps of a 3x3 kernel (row-major cells 0-8, 4 is the centre) in 45-degree steps, and the scrambled cycle of
# the perm control, chosen before any run of it by paper/scripts/choose_perm_ring.py.
RING = [5, 2, 1, 0, 3, 6, 7, 8]
PERM_RING = [5, 1, 3, 2, 6, 8, 0, 7]

def config(name):
    return {**FULL, **ABLATIONS[name][1]}

def ring_tables(turns, ring=RING):
    step = 8 // turns
    turn = torch.arange(turns)
    relative = (turn[None] - turn[:, None]) % turns
    position = torch.full((turns, 9), 4)
    for g in range(turns):
        for angle, pixel in enumerate(ring):
            position[g, pixel] = ring[(angle - g * step) % 8]
    return relative, position

class RingConv(SharedKernelConv):
    def __init__(self, i, o, k=3, lift=False, turns=4, ring=RING):
        super().__init__()
        relative, position = ring_tables(turns, ring)
        if k == 1:
            position = torch.zeros(turns, 1, dtype=torch.long)
        index = position[:, None] if lift else relative[..., None] * k * k + position[:, None]
        self.register_buffer('index', index, persistent=False)
        self.k, self.turns = k, turns
        self.weight = nn.Parameter(nn.init.normal_(torch.empty(o // turns, i if lift else i // turns,
                                                               (1 if lift else turns) * k * k), std=STD))
        self.bn = nn.BatchNorm2d(o // turns)

    def kernel(self):
        w = self.weight[:, :, self.index]
        o, i, out_turn, in_turn, _ = w.shape
        return w.permute(0, 2, 1, 3, 4).reshape(o * out_turn, i * in_turn, self.k, self.k)

    def forward(self, x):
        x = super().forward(x)
        b, c, h, w = x.shape
        return self.bn(x.reshape(b, c // self.turns, self.turns * h, w)).reshape(b, c, h, w)

class GlobalImageNorm(nn.Module):
    def forward(self, x):
        mean = x.mean((2, 3), keepdim=True)
        var = (x - mean).square().mean((2, 3), keepdim=True)
        return (x - mean) / (var + 0.01).sqrt()

class GainHead(Head):
    def __init__(self, channels, turns, gain=HEAD_GAIN):
        super().__init__(channels, turns)
        self.gain = gain

    def forward(self, x, size):
        if self.turns > 1:
            x = x.unflatten(1, (-1, self.turns)).sum(2)
        return F.interpolate(self.gain * self.conv(x), size=size, mode='bilinear', align_corners=False)

def named_kernels(model):
    turns_of_head = {layer.conv: layer.turns for layer in model.modules() if isinstance(layer, Head)}
    for name, layer in model.named_modules():
        if isinstance(layer, (OrientedConv, RingConv)):
            lifted = layer.weight.shape[2] == layer.k * layer.k
            channels = layer.weight.shape[1] * (1 if lifted else getattr(layer, 'turns', 8))
            yield f'{name}.weight', layer.weight, channels * layer.k * layer.k
        elif isinstance(layer, nn.Conv2d):
            yield f'{name}.weight', layer.weight, layer.weight[0].numel() * turns_of_head.get(layer, 1)

class PolypOrientAblation(nn.Module):
    strict_checkpoint_loading = True

    def __init__(self, variant='full'):
        super().__init__()
        self.variant, self.cfg = variant, config(variant)
        self.checkpoint_architecture = f'polyporient_ablation.v1.{variant}'
        state = torch.get_rng_state()
        self._build(self.cfg)
        self._initialise(self.cfg)
        torch.set_rng_state(state)
        PolypOrient('c8', input_norm=True)

    def _build(self, cfg):
        self.input_norm = {'fov': ImageNorm, 'global': GlobalImageNorm, 'none': nn.Identity}[cfg['image_norm']]()
        if cfg['conv'] == 'c8':
            conv, project, lift, turns = OrientedConv, partial(OrientedConv, k=1), partial(OrientedConv, lift=True), 8
        elif cfg['conv'] in ('c4', 'c2'):
            turns = int(cfg['conv'][1])
            conv = partial(RingConv, turns=turns)
            project, lift = partial(RingConv, k=1, turns=turns), partial(RingConv, lift=True, turns=turns)
        elif cfg['conv'] == 'perm':
            turns = 8
            conv = partial(RingConv, turns=8, ring=PERM_RING)
            project, lift = partial(conv, k=1), partial(conv, lift=True)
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
        self.heads = nn.ModuleList(heads if self.deep_supervision else heads[:1])

    @torch.no_grad()
    def _initialise(self, cfg):
        if cfg['init'] == 'default':
            for _, weight, fan_in in named_kernels(self):
                weight.uniform_(-fan_in ** -.5, fan_in ** -.5)
            for head in self.heads:
                bound = (head.conv.in_channels * head.turns) ** -.5
                head.conv.bias.uniform_(-bound, bound)
        elif cfg['sigma'] != STD:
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
        return outputs if side else outputs[0]

    @staticmethod
    def profiling_custom_ops():
        def count(module, inputs, output):
            module.total_ops += torch.DoubleTensor([output.numel() * inputs[0].shape[1] * module.k * module.k])
        return {OrientedConv: count, RingConv: count}

for _name in ABLATIONS:
    register_model(f'polyporient_abl_{_name}')(partial(PolypOrientAblation, _name))
