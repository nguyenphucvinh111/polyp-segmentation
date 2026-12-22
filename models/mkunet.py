"""MK-UNet as in the official code.

Reference:
    Rahman, M. M., & Marculescu, R. (2025).
    MK-UNet: Multi-kernel Lightweight CNN for Medical Image Segmentation.
    ICCV 2025 Workshops (CVAMD), pp. 1042-1051. arXiv:2509.18493.
    Official code: https://github.com/SLDGroup/MK-UNet

Adapted from mkunet_network.py of the official code (commit 2fa8b23), which is under
the BSD 3-Clause License (see THIRD_PARTY_NOTICES.md and licenses/MK-UNet-LICENSE).
The architecture, the module names and the initialisation are unchanged. The official
file has three classes (MK_UNet_T, MK_UNet_S, MK_UNet) that differ only in the default
channels, and its trainer builds every width from MK_UNet(channels=...). Here one class
takes the channels; ``mkunet`` is the paper's main network, channels [16, 32, 64, 96, 160].

Changes:

* The network returns the logits tensor instead of a one-element list. The official
  trainer and tester both use only that element.
* timm is not imported: ``named_apply`` is re-implemented below with the same traversal,
  and ``trunc_normal_tf_`` was only reached by a scheme the network never selects.
* ``F.interpolate(..., mode='bilinear')`` is written with ``align_corners=False``, which
  is the default the official call relies on.

As in the official code, the side heads out1, out2 and out3 are built and run in the
forward pass but their maps are not returned (``return [p4]  #[p4, p3, p2, p1]``), so
they receive no gradient. They are kept because the published parameter and FLOP counts
include them.

Parameters with one class: 315,566 for MK-UNet (the paper gives 0.316M); 27,384 (T),
93,050 (S), 1,150,166 (M), 3,758,118 (L) against 0.027M, 0.093M, 1.15M, 3.76M.
Compute at 256x256 for MK-UNet: 0.328 GMac with thop (which the official code uses) and
0.278 GMac counting convolutions only; the paper gives 0.314 GFLOPs. The other widths
fall between the two counts in the same way (T 0.050-0.067 vs 0.062, L 3.07-3.25 vs 3.19).
No pretrained weights are used, as in the paper.
"""

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model


def gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def named_apply(fn, module, name='', depth_first=True, include_root=False):
    """timm.models.helpers.named_apply: apply ``fn`` to every submodule, children first."""
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = '.'.join((name, child_name)) if name else child_name
        named_apply(fn=fn, module=child_module, name=child_name, depth_first=depth_first, include_root=True)
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


def _init_weights(module, name, scheme=''):
    # Every call in the network uses scheme='normal'; the other official branches
    # (trunc_normal, xavier_normal, kaiming_normal, efficientnet-like) are never reached.
    if scheme != 'normal':
        raise NotImplementedError(scheme)
    if isinstance(module, nn.Conv2d):
        nn.init.normal_(module.weight, std=.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)


def act_layer(act, inplace=False, neg_slope=0.2, n_prelu=1):
    act = act.lower()
    if act == 'relu':
        return nn.ReLU(inplace)
    if act == 'relu6':
        return nn.ReLU6(inplace)
    if act == 'leakyrelu':
        return nn.LeakyReLU(neg_slope, inplace)
    if act == 'prelu':
        return nn.PReLU(num_parameters=n_prelu, init=neg_slope)
    if act == 'gelu':
        return nn.GELU()
    if act == 'hswish':
        return nn.Hardswish(inplace)
    raise NotImplementedError('activation layer [%s] is not found' % act)


def channel_shuffle(x, groups):
    batchsize, num_channels, height, width = x.data.size()
    channels_per_group = num_channels // groups
    x = x.view(batchsize, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    return x.view(batchsize, -1, height, width)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, out_planes=None, ratio=16, activation='relu'):
        super().__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        if self.in_planes < ratio:
            ratio = self.in_planes
        self.reduced_channels = self.in_planes // ratio
        if self.out_planes is None:
            self.out_planes = in_planes
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.activation = act_layer(activation, inplace=True)
        self.fc1 = nn.Conv2d(in_planes, self.reduced_channels, 1, bias=False)
        self.fc2 = nn.Conv2d(self.reduced_channels, self.out_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.init_weights('normal')

    def init_weights(self, scheme=''):
        named_apply(partial(_init_weights, scheme=scheme), self)

    def forward(self, x):
        avg_out = self.fc2(self.activation(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.activation(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7, 11), 'kernel size must be 3 or 7 or 11'
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.init_weights('normal')

    def init_weights(self, scheme=''):
        named_apply(partial(_init_weights, scheme=scheme), self)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class GroupedAttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int, kernel_size=1, groups=1, activation='relu'):
        super().__init__()
        if kernel_size == 1:
            groups = 1
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=kernel_size, stride=1, padding=kernel_size // 2, groups=groups, bias=True),
            nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=kernel_size, stride=1, padding=kernel_size // 2, groups=groups, bias=True),
            nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid())
        self.activation = act_layer(activation, inplace=True)
        self.init_weights('normal')

    def init_weights(self, scheme=''):
        named_apply(partial(_init_weights, scheme=scheme), self)

    def forward(self, g, x):
        psi = self.activation(self.W_g(g) + self.W_x(x))
        return x * self.psi(psi)


class MultiKernelDepthwiseConv(nn.Module):
    def __init__(self, in_channels, kernel_sizes, stride, activation='relu6', dw_parallel=True):
        super().__init__()
        self.in_channels = in_channels
        self.dw_parallel = dw_parallel
        self.dwconvs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.in_channels, self.in_channels, kernel_size, stride, kernel_size // 2,
                          groups=self.in_channels, bias=False),
                nn.BatchNorm2d(self.in_channels),
                act_layer(activation, inplace=True))
            for kernel_size in kernel_sizes])
        self.init_weights('normal')

    def init_weights(self, scheme=''):
        named_apply(partial(_init_weights, scheme=scheme), self)

    def forward(self, x):
        outputs = []
        for dwconv in self.dwconvs:
            dw_out = dwconv(x)
            outputs.append(dw_out)
            if not self.dw_parallel:
                x = x + dw_out
        return outputs


class MultiKernelInvertedResidualBlock(nn.Module):
    """Inverted residual block (MobileNetV2) with parallel 1x1, 3x3 and 5x5 depthwise convolutions."""

    def __init__(self, in_c, out_c, stride, expansion_factor=2, dw_parallel=True, add=True,
                 kernel_sizes=(1, 3, 5), activation='relu6'):
        super().__init__()
        assert stride in [1, 2]
        self.stride = stride
        self.in_c = in_c
        self.out_c = out_c
        self.kernel_sizes = list(kernel_sizes)
        self.add = add
        self.n_scales = len(kernel_sizes)
        self.use_skip_connection = self.stride == 1
        self.ex_c = int(self.in_c * expansion_factor)
        self.pconv1 = nn.Sequential(
            nn.Conv2d(self.in_c, self.ex_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.ex_c),
            act_layer(activation, inplace=True))
        self.multi_scale_dwconv = MultiKernelDepthwiseConv(self.ex_c, self.kernel_sizes, self.stride, activation,
                                                           dw_parallel=dw_parallel)
        self.combined_channels = self.ex_c if self.add else self.ex_c * self.n_scales
        self.pconv2 = nn.Sequential(
            nn.Conv2d(self.combined_channels, self.out_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.out_c))
        if self.use_skip_connection and (self.in_c != self.out_c):
            self.conv1x1 = nn.Conv2d(self.in_c, self.out_c, 1, 1, 0, bias=False)
        self.init_weights('normal')

    def init_weights(self, scheme=''):
        named_apply(partial(_init_weights, scheme=scheme), self)

    def forward(self, x):
        dwconv_outs = self.multi_scale_dwconv(self.pconv1(x))
        if self.add:
            dout = 0
            for dwout in dwconv_outs:
                dout = dout + dwout
        else:
            dout = torch.cat(dwconv_outs, dim=1)
        dout = channel_shuffle(dout, gcd(self.combined_channels, self.out_c))
        out = self.pconv2(dout)
        if self.use_skip_connection:
            if self.in_c != self.out_c:
                x = self.conv1x1(x)
            return x + out
        return out


def mk_irb_bottleneck(in_c, out_c, n, s, expansion_factor=2, dw_parallel=True, add=True,
                      kernel_sizes=(1, 3, 5), activation='relu6'):
    """A series of multi-kernel inverted residual blocks."""
    convs = [MultiKernelInvertedResidualBlock(in_c, out_c, s, expansion_factor=expansion_factor,
                                              dw_parallel=dw_parallel, add=add, kernel_sizes=kernel_sizes,
                                              activation=activation)]
    for _ in range(1, n):
        convs.append(MultiKernelInvertedResidualBlock(out_c, out_c, 1, expansion_factor=expansion_factor,
                                                      dw_parallel=dw_parallel, add=add, kernel_sizes=kernel_sizes,
                                                      activation=activation))
    return nn.Sequential(*convs)


# Widths from the official trainer (NET_CONFIGS in train_polyp.py).
CHANNELS = {
    'T': [4, 8, 16, 24, 32],
    'S': [8, 16, 32, 48, 80],
    'base': [16, 32, 64, 96, 160],
    'M': [32, 64, 128, 192, 320],
    'L': [64, 128, 256, 384, 512],
}


def _up2(x):
    return F.interpolate(x, scale_factor=(2, 2), mode='bilinear', align_corners=False)


@register_model('mkunet')
class MK_UNet(nn.Module):
    """MK-UNet. Returns the final logits at the input size (the input side must be a multiple of 32)."""

    def __init__(self, num_classes: int = 1, in_channels: int = 3, channels=None, depths=(1, 1, 1, 1, 1),
                 kernel_sizes=(1, 3, 5), expansion_factor=2, gag_kernel=3, **kwargs):
        super().__init__()
        channels = list(channels or CHANNELS['base'])
        irb = partial(mk_irb_bottleneck, expansion_factor=expansion_factor, dw_parallel=True, add=True,
                      kernel_sizes=kernel_sizes)

        self.encoder1 = irb(in_channels, channels[0], depths[0], 1)
        self.encoder2 = irb(channels[0], channels[1], depths[1], 1)
        self.encoder3 = irb(channels[1], channels[2], depths[2], 1)
        self.encoder4 = irb(channels[2], channels[3], depths[3], 1)
        self.encoder5 = irb(channels[3], channels[4], depths[4], 1)

        self.AG1 = GroupedAttentionGate(F_g=channels[3], F_l=channels[3], F_int=channels[3] // 2,
                                        kernel_size=gag_kernel, groups=channels[3] // 2)
        self.AG2 = GroupedAttentionGate(F_g=channels[2], F_l=channels[2], F_int=channels[2] // 2,
                                        kernel_size=gag_kernel, groups=channels[2] // 2)
        self.AG3 = GroupedAttentionGate(F_g=channels[1], F_l=channels[1], F_int=channels[1] // 2,
                                        kernel_size=gag_kernel, groups=channels[1] // 2)
        self.AG4 = GroupedAttentionGate(F_g=channels[0], F_l=channels[0], F_int=channels[0] // 2,
                                        kernel_size=gag_kernel, groups=channels[0] // 2)

        self.decoder1 = irb(channels[4], channels[3], 1, 1)
        self.decoder2 = irb(channels[3], channels[2], 1, 1)
        self.decoder3 = irb(channels[2], channels[1], 1, 1)
        self.decoder4 = irb(channels[1], channels[0], 1, 1)
        self.decoder5 = irb(channels[0], channels[0], 1, 1)

        self.CA1 = ChannelAttention(channels[4], ratio=16)
        self.CA2 = ChannelAttention(channels[3], ratio=16)
        self.CA3 = ChannelAttention(channels[2], ratio=16)
        self.CA4 = ChannelAttention(channels[1], ratio=8)
        self.CA5 = ChannelAttention(channels[0], ratio=4)

        self.SA = SpatialAttention()

        self.out1 = nn.Conv2d(channels[2], num_classes, kernel_size=1)
        self.out2 = nn.Conv2d(channels[1], num_classes, kernel_size=1)
        self.out3 = nn.Conv2d(channels[0], num_classes, kernel_size=1)
        self.out4 = nn.Conv2d(channels[0], num_classes, kernel_size=1)

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        # Encoder
        out = F.max_pool2d(self.encoder1(x), 2, 2)
        t1 = out
        out = F.max_pool2d(self.encoder2(out), 2, 2)
        t2 = out
        out = F.max_pool2d(self.encoder3(out), 2, 2)
        t3 = out
        out = F.max_pool2d(self.encoder4(out), 2, 2)
        t4 = out
        out = F.max_pool2d(self.encoder5(out), 2, 2)    # bottleneck, H/32

        # Decoder
        out = self.CA1(out) * out
        out = self.SA(out) * out
        out = F.relu(_up2(self.decoder1(out)))
        t4 = self.AG1(g=out, x=t4)
        out = torch.add(out, t4)

        out = self.CA2(out) * out
        out = self.SA(out) * out
        out = F.relu(_up2(self.decoder2(out)))
        p1 = F.interpolate(self.out1(out), scale_factor=(8, 8), mode='bilinear', align_corners=False)
        t3 = self.AG2(g=out, x=t3)
        out = torch.add(out, t3)

        out = self.CA3(out) * out
        out = self.SA(out) * out
        out = F.relu(_up2(self.decoder3(out)))
        p2 = F.interpolate(self.out2(out), scale_factor=(4, 4), mode='bilinear', align_corners=False)
        t2 = self.AG3(g=out, x=t2)
        out = torch.add(out, t2)

        out = self.CA4(out) * out
        out = self.SA(out) * out
        out = F.relu(_up2(self.decoder4(out)))
        p3 = F.interpolate(self.out3(out), scale_factor=(2, 2), mode='bilinear', align_corners=False)
        t1 = self.AG4(g=out, x=t1)
        out = torch.add(out, t1)

        out = self.CA5(out) * out
        out = self.SA(out) * out
        out = F.relu(_up2(self.decoder5(out)))

        p4 = self.out4(out)
        del p1, p2, p3   # computed but not returned, as in the official code
        return p4


def _width(key):
    class _MKUNetWidth(MK_UNet):
        def __init__(self, num_classes: int = 1, in_channels: int = 3, **kwargs):
            super().__init__(num_classes, in_channels, channels=CHANNELS[key], **kwargs)
    _MKUNetWidth.__name__ = _MKUNetWidth.__qualname__ = f'MK_UNet_{key}'
    return _MKUNetWidth


# The other published widths, for the parameter check only; only ``mkunet`` is trained.
MK_UNet_T = register_model('mkunet_t')(_width('T'))
MK_UNet_S = register_model('mkunet_s')(_width('S'))
MK_UNet_M = register_model('mkunet_m')(_width('M'))
MK_UNet_L = register_model('mkunet_l')(_width('L'))
