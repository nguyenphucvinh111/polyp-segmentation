"""EGE-UNet as in the official code.

Reference:
    Ruan, J., Xie, M., Gao, J., Liu, T., & Fu, Y. (2023).
    EGE-UNet: an Efficient Group Enhanced UNet for skin lesion segmentation. MICCAI 2023.
    arXiv:2307.08473. Official code: https://github.com/JCruan519/EGE-UNet

Adapted from models/egeunet.py of the official code, which is under the Apache License 2.0
(http://www.apache.org/licenses/LICENSE-2.0; see THIRD_PARTY_NOTICES.md). The
architecture, the module names and the initialisation are unchanged, with the official
configuration c_list = [8, 16, 24, 32, 48, 64], bridge = True, gt_ds = True. Changes:

* The network returns logits instead of sigmoid probabilities, as the other models do.
  The loss applies the sigmoid.
* In training it returns the five deep-supervision maps followed by the final map
  (official order: gt_pre5 ... gt_pre1, then out). In evaluation it returns only the
  final map. The official loss weights the side outputs 0.1 to 0.5; the shared recipe
  weights every output 1.
* The prints and the unused timm and einops imports are removed. trunc_normal_ was
  only used for nn.Linear, which the network does not have.

As in the official code, each GAB bridge receives the side output before the sigmoid
as its mask channel.

Parameters: 53,374 with one class (the paper gives 0.053M). Compute: 0.072 GMac at 256x256
(the paper gives 0.072 GFLOPs). No pretrained weights are
used, as in the paper.

The repo's earlier ``egeunet`` (models/ege_unet.py) rewrites GHPA differently: scalar
weights and a 3x3 conv instead of the learned 8x8 / 8 maps, and no norm1, norm2 or ldw.
It has 159,363 parameters.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model


class LayerNorm(nn.Module):
    """LayerNorm for channels_last or channels_first tensors (ConvNeXt style)."""

    def __init__(self, normalized_shape, eps=1e-6, data_format='channels_last'):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if data_format not in ('channels_last', 'channels_first'):
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == 'channels_last':
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class group_aggregation_bridge(nn.Module):
    def __init__(self, dim_xh, dim_xl, k_size=3, d_list=(1, 2, 5, 7)):
        super().__init__()
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, 1)
        group_size = dim_xl // 2

        def group(d):
            return nn.Sequential(
                LayerNorm(normalized_shape=group_size + 1, data_format='channels_first'),
                nn.Conv2d(group_size + 1, group_size + 1, kernel_size=3, stride=1,
                          padding=(k_size + (k_size - 1) * (d - 1)) // 2, dilation=d, groups=group_size + 1))
        self.g0, self.g1, self.g2, self.g3 = (group(d) for d in d_list)
        self.tail_conv = nn.Sequential(
            LayerNorm(normalized_shape=dim_xl * 2 + 4, data_format='channels_first'),
            nn.Conv2d(dim_xl * 2 + 4, dim_xl, 1))

    def forward(self, xh, xl, mask):
        xh = self.pre_project(xh)
        xh = F.interpolate(xh, size=[xl.size(2), xl.size(3)], mode='bilinear', align_corners=True)
        xh = torch.chunk(xh, 4, dim=1)
        xl = torch.chunk(xl, 4, dim=1)
        x0 = self.g0(torch.cat((xh[0], xl[0], mask), dim=1))
        x1 = self.g1(torch.cat((xh[1], xl[1], mask), dim=1))
        x2 = self.g2(torch.cat((xh[2], xl[2], mask), dim=1))
        x3 = self.g3(torch.cat((xh[3], xl[3], mask), dim=1))
        return self.tail_conv(torch.cat((x0, x1, x2, x3), dim=1))


class Grouped_multi_axis_Hadamard_Product_Attention(nn.Module):
    def __init__(self, dim_in, dim_out, x=8, y=8):
        super().__init__()
        c_dim_in = dim_in // 4
        k_size = 3
        pad = (k_size - 1) // 2
        self.params_xy = nn.Parameter(torch.ones(1, c_dim_in, x, y))
        self.conv_xy = nn.Sequential(nn.Conv2d(c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in),
                                     nn.GELU(), nn.Conv2d(c_dim_in, c_dim_in, 1))
        self.params_zx = nn.Parameter(torch.ones(1, 1, c_dim_in, x))
        self.conv_zx = nn.Sequential(nn.Conv1d(c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in),
                                     nn.GELU(), nn.Conv1d(c_dim_in, c_dim_in, 1))
        self.params_zy = nn.Parameter(torch.ones(1, 1, c_dim_in, y))
        self.conv_zy = nn.Sequential(nn.Conv1d(c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in),
                                     nn.GELU(), nn.Conv1d(c_dim_in, c_dim_in, 1))
        self.dw = nn.Sequential(nn.Conv2d(c_dim_in, c_dim_in, 1), nn.GELU(),
                                nn.Conv2d(c_dim_in, c_dim_in, kernel_size=3, padding=1, groups=c_dim_in))
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format='channels_first')
        self.ldw = nn.Sequential(nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
                                 nn.GELU(), nn.Conv2d(dim_in, dim_out, 1))

    def forward(self, x):
        x = self.norm1(x)
        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)
        # ----------xy----------
        x1 = x1 * self.conv_xy(F.interpolate(self.params_xy, size=x1.shape[2:4], mode='bilinear', align_corners=True))
        # ----------zx----------
        x2 = x2.permute(0, 3, 1, 2)
        x2 = x2 * self.conv_zx(F.interpolate(self.params_zx, size=x2.shape[2:4], mode='bilinear',
                                             align_corners=True).squeeze(0)).unsqueeze(0)
        x2 = x2.permute(0, 2, 3, 1)
        # ----------zy----------
        x3 = x3.permute(0, 2, 1, 3)
        x3 = x3 * self.conv_zy(F.interpolate(self.params_zy, size=x3.shape[2:4], mode='bilinear',
                                             align_corners=True).squeeze(0)).unsqueeze(0)
        x3 = x3.permute(0, 2, 1, 3)
        # ----------dw----------
        x4 = self.dw(x4)
        x = self.norm2(torch.cat([x1, x2, x3, x4], dim=1))
        return self.ldw(x)


GHPA = Grouped_multi_axis_Hadamard_Product_Attention


@register_model('egeunet_orig')
class EGEUNetOrig(nn.Module):
    """EGE-UNet. Evaluation returns the final logits; training returns [gt_pre5 ... gt_pre1, final]."""

    def __init__(self, num_classes: int = 1, in_channels: int = 3, c_list=(8, 16, 24, 32, 48, 64)):
        super().__init__()
        self.encoder1 = nn.Sequential(nn.Conv2d(in_channels, c_list[0], 3, stride=1, padding=1))
        self.encoder2 = nn.Sequential(nn.Conv2d(c_list[0], c_list[1], 3, stride=1, padding=1))
        self.encoder3 = nn.Sequential(nn.Conv2d(c_list[1], c_list[2], 3, stride=1, padding=1))
        self.encoder4 = nn.Sequential(GHPA(c_list[2], c_list[3]))
        self.encoder5 = nn.Sequential(GHPA(c_list[3], c_list[4]))
        self.encoder6 = nn.Sequential(GHPA(c_list[4], c_list[5]))

        self.GAB1 = group_aggregation_bridge(c_list[1], c_list[0])
        self.GAB2 = group_aggregation_bridge(c_list[2], c_list[1])
        self.GAB3 = group_aggregation_bridge(c_list[3], c_list[2])
        self.GAB4 = group_aggregation_bridge(c_list[4], c_list[3])
        self.GAB5 = group_aggregation_bridge(c_list[5], c_list[4])

        self.gt_conv1 = nn.Sequential(nn.Conv2d(c_list[4], 1, 1))
        self.gt_conv2 = nn.Sequential(nn.Conv2d(c_list[3], 1, 1))
        self.gt_conv3 = nn.Sequential(nn.Conv2d(c_list[2], 1, 1))
        self.gt_conv4 = nn.Sequential(nn.Conv2d(c_list[1], 1, 1))
        self.gt_conv5 = nn.Sequential(nn.Conv2d(c_list[0], 1, 1))

        self.decoder1 = nn.Sequential(GHPA(c_list[5], c_list[4]))
        self.decoder2 = nn.Sequential(GHPA(c_list[4], c_list[3]))
        self.decoder3 = nn.Sequential(GHPA(c_list[3], c_list[2]))
        self.decoder4 = nn.Sequential(nn.Conv2d(c_list[2], c_list[1], 3, stride=1, padding=1))
        self.decoder5 = nn.Sequential(nn.Conv2d(c_list[1], c_list[0], 3, stride=1, padding=1))

        self.ebn1 = nn.GroupNorm(4, c_list[0])
        self.ebn2 = nn.GroupNorm(4, c_list[1])
        self.ebn3 = nn.GroupNorm(4, c_list[2])
        self.ebn4 = nn.GroupNorm(4, c_list[3])
        self.ebn5 = nn.GroupNorm(4, c_list[4])
        self.dbn1 = nn.GroupNorm(4, c_list[4])
        self.dbn2 = nn.GroupNorm(4, c_list[3])
        self.dbn3 = nn.GroupNorm(4, c_list[2])
        self.dbn4 = nn.GroupNorm(4, c_list[1])
        self.dbn5 = nn.GroupNorm(4, c_list[0])

        self.final = nn.Conv2d(c_list[0], num_classes, kernel_size=1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv1d):
            n = m.kernel_size[0] * m.out_channels
            m.weight.data.normal_(0, math.sqrt(2. / n))
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    @staticmethod
    def _up(x, factor):
        return F.interpolate(x, scale_factor=factor, mode='bilinear', align_corners=True)

    def forward(self, x):
        out = F.gelu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2))
        t1 = out                                                    # b, c0, H/2, W/2
        out = F.gelu(F.max_pool2d(self.ebn2(self.encoder2(out)), 2, 2))
        t2 = out                                                    # b, c1, H/4, W/4
        out = F.gelu(F.max_pool2d(self.ebn3(self.encoder3(out)), 2, 2))
        t3 = out                                                    # b, c2, H/8, W/8
        out = F.gelu(F.max_pool2d(self.ebn4(self.encoder4(out)), 2, 2))
        t4 = out                                                    # b, c3, H/16, W/16
        out = F.gelu(F.max_pool2d(self.ebn5(self.encoder5(out)), 2, 2))
        t5 = out                                                    # b, c4, H/32, W/32
        out = F.gelu(self.encoder6(out))                            # b, c5, H/32, W/32
        t6 = out

        out5 = F.gelu(self.dbn1(self.decoder1(out)))                # b, c4, H/32, W/32
        gt_pre5 = self.gt_conv1(out5)
        t5 = self.GAB5(t6, t5, gt_pre5)
        gt_pre5 = self._up(gt_pre5, 32)
        out5 = torch.add(out5, t5)

        out4 = F.gelu(self._up(self.dbn2(self.decoder2(out5)), 2))  # b, c3, H/16, W/16
        gt_pre4 = self.gt_conv2(out4)
        t4 = self.GAB4(t5, t4, gt_pre4)
        gt_pre4 = self._up(gt_pre4, 16)
        out4 = torch.add(out4, t4)

        out3 = F.gelu(self._up(self.dbn3(self.decoder3(out4)), 2))  # b, c2, H/8, W/8
        gt_pre3 = self.gt_conv3(out3)
        t3 = self.GAB3(t4, t3, gt_pre3)
        gt_pre3 = self._up(gt_pre3, 8)
        out3 = torch.add(out3, t3)

        out2 = F.gelu(self._up(self.dbn4(self.decoder4(out3)), 2))  # b, c1, H/4, W/4
        gt_pre2 = self.gt_conv4(out2)
        t2 = self.GAB2(t3, t2, gt_pre2)
        gt_pre2 = self._up(gt_pre2, 4)
        out2 = torch.add(out2, t2)

        out1 = F.gelu(self._up(self.dbn5(self.decoder5(out2)), 2))  # b, c0, H/2, W/2
        gt_pre1 = self.gt_conv5(out1)
        t1 = self.GAB1(t2, t1, gt_pre1)
        gt_pre1 = self._up(gt_pre1, 2)
        out1 = torch.add(out1, t1)

        out0 = self._up(self.final(out1), 2)                        # b, num_class, H, W
        if self.training:
            return [gt_pre5, gt_pre4, gt_pre3, gt_pre2, gt_pre1, out0]
        return out0
