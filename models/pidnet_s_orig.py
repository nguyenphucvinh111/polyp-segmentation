"""PIDNet-S as in the official code.

Reference:
    Xu, J., Xiong, Z., & Bhattacharyya, S. P. (2023).
    PIDNet: A Real-time Semantic Segmentation Network Inspired by PID Controllers. CVPR 2023.
    arXiv:2206.02066. Official code: https://github.com/XuJiacong/PIDNet
    (MIT License, Copyright (c) 2022 Jiacong Xu; see THIRD_PARTY_NOTICES.md).

This file follows models/pidnet.py and models/model_utils.py of the official code for
PIDNet-S: m=2, n=3, planes=32, ppm_planes=96, head_planes=128, PAPPM and Light_Bag.
Module names are those of the official code. Its weight initialisation is used too:
Kaiming normal (fan_out) for convolutions, ones and zeros for BatchNorm.

Outputs:
* Evaluation: the official inference network (``get_pred_model``), i.e. the final head
  only, upsampled to the input size.
* Training: the official network has two extra heads. ``seghead_p`` predicts the mask
  from the P branch; it is kept and returned before the final output, so the shared
  recipe supervises both. ``seghead_d`` predicts boundaries and is trained with a
  boundary loss and a boundary-aware loss that need edge labels. The shared recipe has
  neither, so that head is left out.

Pretraining: the paper initialises PIDNet from ImageNet weights. Here it is trained from
scratch like the other baselines, which should be stated in the paper.

Parameters: 7,625,715 for the inference network with 19 classes (the paper gives 7.6M).
With one class it has 7,623,393, plus 74,241 for seghead_p, which is used only in
training. Compute: 47.2 GMac at 2048x1024 with 19 classes (the paper gives 47.6 GFLOPs).

The repo's earlier ``pidnet_s`` (models/pidnet_s.py) differs from the official network.
Its I branch uses BasicBlock instead of Bottleneck in layer5, so PAPPM receives 256
channels instead of 512. Its P and D branches are different, ``layer5_d`` is missing, and
it has no auxiliary head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model

ALIGN = False      # algc in the official code


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.no_relu = no_relu

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out)) + residual
        return out if self.no_relu else self.relu(out)


class Bottleneck(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=True):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.no_relu = no_relu

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out)) + residual
        return out if self.no_relu else self.relu(out)


class segmenthead(nn.Module):
    def __init__(self, inplanes, interplanes, outplanes):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes)
        self.conv1 = nn.Conv2d(inplanes, interplanes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(interplanes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(interplanes, outplanes, 1, bias=True)

    def forward(self, x):
        x = self.conv1(self.relu(self.bn1(x)))
        return self.conv2(self.relu(self.bn2(x)))


def _bn_relu_conv(cin, cout, k=1, groups=1):
    return nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
                         nn.Conv2d(cin, cout, k, padding=k // 2, groups=groups, bias=False))


class PAPPM(nn.Module):
    def __init__(self, inplanes, branch_planes, outplanes):
        super().__init__()
        def pooled(k, s):
            return nn.Sequential(nn.AvgPool2d(k, stride=s, padding=k // 2), *_bn_relu_conv(inplanes, branch_planes))
        self.scale1 = pooled(5, 2)
        self.scale2 = pooled(9, 4)
        self.scale3 = pooled(17, 8)
        self.scale4 = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), *_bn_relu_conv(inplanes, branch_planes))
        self.scale0 = _bn_relu_conv(inplanes, branch_planes)
        self.scale_process = _bn_relu_conv(branch_planes * 4, branch_planes * 4, 3, groups=4)
        self.compression = _bn_relu_conv(branch_planes * 5, outplanes)
        self.shortcut = _bn_relu_conv(inplanes, outplanes)

    def forward(self, x):
        size = x.shape[-2:]
        x_ = self.scale0(x)
        scales = [F.interpolate(s(x), size=size, mode='bilinear', align_corners=ALIGN) + x_
                  for s in (self.scale1, self.scale2, self.scale3, self.scale4)]
        scale_out = self.scale_process(torch.cat(scales, 1))
        return self.compression(torch.cat([x_, scale_out], 1)) + self.shortcut(x)


class PagFM(nn.Module):
    def __init__(self, in_channels, mid_channels):
        super().__init__()
        self.f_x = nn.Sequential(nn.Conv2d(in_channels, mid_channels, 1, bias=False), nn.BatchNorm2d(mid_channels))
        self.f_y = nn.Sequential(nn.Conv2d(in_channels, mid_channels, 1, bias=False), nn.BatchNorm2d(mid_channels))

    def forward(self, x, y):
        size = x.shape[-2:]
        y_q = F.interpolate(self.f_y(y), size=size, mode='bilinear', align_corners=False)
        sim_map = torch.sigmoid(torch.sum(self.f_x(x) * y_q, dim=1, keepdim=True))
        y = F.interpolate(y, size=size, mode='bilinear', align_corners=False)
        return (1 - sim_map) * x + sim_map * y


class Light_Bag(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_p = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))
        self.conv_i = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))

    def forward(self, p, i, d):
        edge_att = torch.sigmoid(d)
        return self.conv_p((1 - edge_att) * i + p) + self.conv_i(i + edge_att * p)


@register_model('pidnet_s_orig')
class PIDNetSOrig(nn.Module):
    """PIDNet-S. Evaluation returns the final logits; training returns [P head, final]."""

    def __init__(self, num_classes: int = 1, in_channels: int = 3, aux_head: bool = True,
                 m: int = 2, n: int = 3, planes: int = 32, ppm_planes: int = 96, head_planes: int = 128):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, planes, 3, stride=2, padding=1), nn.BatchNorm2d(planes), nn.ReLU(inplace=True),
            nn.Conv2d(planes, planes, 3, stride=2, padding=1), nn.BatchNorm2d(planes), nn.ReLU(inplace=True))
        self.relu = nn.ReLU(inplace=True)
        # I branch
        self.layer1 = self._make_layer(BasicBlock, planes, planes, m)
        self.layer2 = self._make_layer(BasicBlock, planes, planes * 2, m, stride=2)
        self.layer3 = self._make_layer(BasicBlock, planes * 2, planes * 4, n, stride=2)
        self.layer4 = self._make_layer(BasicBlock, planes * 4, planes * 8, n, stride=2)
        self.layer5 = self._make_layer(Bottleneck, planes * 8, planes * 8, 2, stride=2)
        # P branch
        self.compression3 = nn.Sequential(nn.Conv2d(planes * 4, planes * 2, 1, bias=False), nn.BatchNorm2d(planes * 2))
        self.compression4 = nn.Sequential(nn.Conv2d(planes * 8, planes * 2, 1, bias=False), nn.BatchNorm2d(planes * 2))
        self.pag3 = PagFM(planes * 2, planes)
        self.pag4 = PagFM(planes * 2, planes)
        self.layer3_ = self._make_layer(BasicBlock, planes * 2, planes * 2, m)
        self.layer4_ = self._make_layer(BasicBlock, planes * 2, planes * 2, m)
        self.layer5_ = self._make_layer(Bottleneck, planes * 2, planes * 2, 1)
        # D branch (m == 2, i.e. PIDNet-S and -M)
        self.layer3_d = self._make_single_layer(BasicBlock, planes * 2, planes)
        self.layer4_d = self._make_layer(Bottleneck, planes, planes, 1)
        self.diff3 = nn.Sequential(nn.Conv2d(planes * 4, planes, 3, padding=1, bias=False), nn.BatchNorm2d(planes))
        self.diff4 = nn.Sequential(nn.Conv2d(planes * 8, planes * 2, 3, padding=1, bias=False), nn.BatchNorm2d(planes * 2))
        self.spp = PAPPM(planes * 16, ppm_planes, planes * 4)
        self.dfm = Light_Bag(planes * 4, planes * 4)
        self.layer5_d = self._make_layer(Bottleneck, planes * 2, planes * 2, 1)
        if aux_head:
            self.seghead_p = segmenthead(planes * 2, head_planes, num_classes)
        self.aux_head = aux_head
        self.final_layer = segmenthead(planes * 4, head_planes, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    @staticmethod
    def _downsample(block, inplanes, planes, stride):
        if stride != 1 or inplanes != planes * block.expansion:
            return nn.Sequential(nn.Conv2d(inplanes, planes * block.expansion, 1, stride=stride, bias=False),
                                 nn.BatchNorm2d(planes * block.expansion))
        return None

    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        layers = [block(inplanes, planes, stride, self._downsample(block, inplanes, planes, stride))]
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(inplanes, planes, stride=1, no_relu=(i == blocks - 1)))
        return nn.Sequential(*layers)

    def _make_single_layer(self, block, inplanes, planes, stride=1):
        return block(inplanes, planes, stride, self._downsample(block, inplanes, planes, stride), no_relu=True)

    def forward(self, x):
        size = x.shape[-2:]
        out_size = [x.shape[-2] // 8, x.shape[-1] // 8]

        x = self.conv1(x)
        x = self.layer1(x)
        x = self.relu(self.layer2(self.relu(x)))
        x_ = self.layer3_(x)
        x_d = self.layer3_d(x)
        x = self.relu(self.layer3(x))
        x_ = self.pag3(x_, self.compression3(x))
        x_d = x_d + F.interpolate(self.diff3(x), size=out_size, mode='bilinear', align_corners=ALIGN)
        temp_p = x_

        x = self.relu(self.layer4(x))
        x_ = self.layer4_(self.relu(x_))
        x_d = self.layer4_d(self.relu(x_d))
        x_ = self.pag4(x_, self.compression4(x))
        x_d = x_d + F.interpolate(self.diff4(x), size=out_size, mode='bilinear', align_corners=ALIGN)

        x_ = self.layer5_(self.relu(x_))
        x_d = self.layer5_d(self.relu(x_d))
        x = F.interpolate(self.spp(self.layer5(x)), size=out_size, mode='bilinear', align_corners=ALIGN)
        out = self.final_layer(self.dfm(x_, x, x_d))
        out = F.interpolate(out, size=size, mode='bilinear', align_corners=ALIGN)
        if self.training and self.aux_head:
            aux = F.interpolate(self.seghead_p(temp_p), size=size, mode='bilinear', align_corners=ALIGN)
            return [aux, out]
        return out
