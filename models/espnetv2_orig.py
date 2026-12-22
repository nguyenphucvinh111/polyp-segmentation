"""ESPNetv2 segmentation network as in the code of the paper.

Reference:
    Mehta, S., Rastegari, M., Shapiro, L., & Hajishirzi, H. (2019).
    ESPNetv2: A Light-weight, Power Efficient, and General Purpose Convolutional Neural
    Network. CVPR 2019. arXiv:1811.11431.
    Code: https://github.com/sacmehta/ESPNetv2, folder segmentation/ ("the source code that
    we used for semantic segmentation in our paper"; MIT License, Copyright (c) 2018
    Sachin Mehta; see THIRD_PARTY_NOTICES.md).

This file follows segmentation/cnn/Model.py (EESP, DownSampler, EESPNet),
segmentation/cnn/SegmentationModel.py (EESPNet_Seg) and segmentation/cnn/cnn_utils.py
(CBR, BR, CB, C, CDilated, PSPModule):

* Encoder EESPNet with repetitions [0, 3, 7, 3], r_lim [13, 11, 9, 7, 5] and K = 4.
  Every strided level has input reinforcement from the image. Level 5 and the
  classifier are removed, as in EESPNet_Seg.
* Head: level 4 is projected to the width of level 3, upsampled and concatenated with
  level 3. Then come an EESP block, the pyramid module, a projection to the classes,
  and merging with level 2 and level 1.
* Output: the final map upsampled x2. In training, the code also returns the level-3
  projection upsampled x8, and its loss is added with weight 1 (train_utils.py:
  ``loss = loss1 + loss2``). Both are returned in training, the final map last.

Width factor: the paper does not say which s its segmentation results use, and
segmentation/main.py defaults to s = 1. The paper reports FLOPs at the evaluation size:
2.7B on Cityscapes (1024x512) and 0.76B on PASCAL VOC (384x384). This file gives, in GMac
for s = 1 / 1.25 / 1.5 / 2: 1.69 / 2.45 / 3.36 / 5.67 at 1024x512 with 20 classes, and
0.48 / 0.69 / 0.95 / 1.60 at 384x384 with 21 classes. The counter skips BatchNorm,
PReLU and pooling, so it can only count less than the paper. s = 1.25, one of the
released ImageNet widths, is the only width that matches; s = 1 would be about 37% below. The official segmentation code can load ImageNet
weights for the encoder (``--pretrained``, empty by default), and the paper does not say
whether it does. Here the network is trained from scratch like the other baselines.
Module names follow the official code; the encoder keeps its Kaiming initialisation.
As in the official code, the PReLU of the three strided EESP blocks is created but not
used (they return before it); its 48 + 80 + 160 weights at s = 1.25 are counted.

Parameters: 508,958 with one class, s = 1.25 (335,614 with s = 1).

The repo's earlier ``espnetv2`` (models/espnetv2.py) is a different, simplified network:
three stages of one or two EESP blocks and a plain two-step decoder.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model


class CBR(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(nIn, nOut, kSize, stride=stride, padding=(kSize - 1) // 2, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(nOut)
        self.act = nn.PReLU(nOut)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class BR(nn.Module):
    def __init__(self, nOut):
        super().__init__()
        self.bn = nn.BatchNorm2d(nOut)
        self.act = nn.PReLU(nOut)

    def forward(self, x):
        return self.act(self.bn(x))


class CB(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(nIn, nOut, kSize, stride=stride, padding=(kSize - 1) // 2, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(nOut)

    def forward(self, x):
        return self.bn(self.conv(x))


class C(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(nIn, nOut, kSize, stride=stride, padding=(kSize - 1) // 2, bias=False, groups=groups)

    def forward(self, x):
        return self.conv(x)


class CDilated(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, d=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(nIn, nOut, kSize, stride=stride, padding=(kSize - 1) // 2 * d, bias=False,
                              dilation=d, groups=groups)

    def forward(self, x):
        return self.conv(x)


class EESP(nn.Module):
    """Extremely Efficient Spatial Pyramid of depth-wise dilated separable convolutions."""

    RECEPTIVE_TO_DILATION = {3: 1, 5: 2, 7: 3, 9: 4, 11: 5, 13: 6, 15: 7, 17: 8}

    def __init__(self, nIn, nOut, stride=1, k=4, r_lim=7, down_method='esp'):
        super().__init__()
        self.stride = stride
        n = nOut // k
        assert n * k == nOut, 'nOut must be divisible by k for depth-wise convolution'
        self.proj_1x1 = CBR(nIn, n, 1, stride=1, groups=k)
        self.k_sizes = sorted(3 + 2 * i if 3 + 2 * i <= r_lim else 3 for i in range(k))
        self.spp_dw = nn.ModuleList(CDilated(n, n, 3, stride=stride, groups=n, d=self.RECEPTIVE_TO_DILATION[s])
                                    for s in self.k_sizes)
        self.conv_1x1_exp = CB(nOut, nOut, 1, 1, groups=k)
        self.br_after_cat = BR(nOut)
        self.module_act = nn.PReLU(nOut)
        self.downAvg = down_method == 'avg'

    def forward(self, x):
        output1 = self.proj_1x1(x)
        output = [self.spp_dw[0](output1)]
        for branch in self.spp_dw[1:]:
            output.append(branch(output1) + output[-1])        # hierarchical feature fusion
        expanded = self.conv_1x1_exp(self.br_after_cat(torch.cat(output, 1)))
        if self.stride == 2 and self.downAvg:
            return expanded
        if expanded.size() == x.size():
            expanded = expanded + x
        return self.module_act(expanded)


class DownSampler(nn.Module):
    def __init__(self, nin, nout, k=4, r_lim=9, reinf=True, image_channels=3):
        super().__init__()
        self.eesp = EESP(nin, nout - nin, stride=2, k=k, r_lim=r_lim, down_method='avg')
        self.avg = nn.AvgPool2d(kernel_size=3, padding=1, stride=2)
        if reinf:
            self.inp_reinf = nn.Sequential(CBR(image_channels, image_channels, 3, 1), CB(image_channels, nout, 1, 1))
        self.act = nn.PReLU(nout)

    def forward(self, x, image=None):
        avg_out = self.avg(x)
        output = torch.cat([avg_out, self.eesp(x)], 1)
        if image is not None:
            while image.size(2) != avg_out.size(2):
                image = F.avg_pool2d(image, kernel_size=3, padding=1, stride=2)
            output = output + self.inp_reinf(image)
        return self.act(output)


class EESPNetEncoder(nn.Module):
    """EESPNet up to level 4 (EESPNet_Seg deletes level 5 and the classifier)."""

    def __init__(self, s=1.0, in_channels=3):
        super().__init__()
        reps = [0, 3, 7, 3]
        r_lim = [13, 11, 9, 7, 5]
        K = [4] * len(r_lim)
        base = 32
        config = [base] * 5
        base_s = 0
        for i in range(5):
            if i == 0:
                base_s = math.ceil(int(base * s) / K[0]) * K[0]
                config[i] = base if base_s > base else base_s
            else:
                config[i] = base_s * pow(2, i)
        self.config = config
        self.level1 = CBR(in_channels, config[0], 3, 2)
        self.level2_0 = DownSampler(config[0], config[1], k=K[0], r_lim=r_lim[0], image_channels=in_channels)
        self.level3_0 = DownSampler(config[1], config[2], k=K[1], r_lim=r_lim[1], image_channels=in_channels)
        self.level3 = nn.ModuleList(EESP(config[2], config[2], stride=1, k=K[2], r_lim=r_lim[2]) for _ in range(reps[1]))
        self.level4_0 = DownSampler(config[2], config[3], k=K[2], r_lim=r_lim[2], image_channels=in_channels)
        self.level4 = nn.ModuleList(EESP(config[3], config[3], stride=1, k=K[3], r_lim=r_lim[3]) for _ in range(reps[2]))
        for module in self.modules():                       # EESPNet.init_params
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, image):
        out_l1 = self.level1(image)
        out_l2 = self.level2_0(out_l1, image)
        out_l3 = self.level3_0(out_l2, image)
        for layer in self.level3:
            out_l3 = layer(out_l3)
        out_l4 = self.level4_0(out_l3, image)
        for layer in self.level4:
            out_l4 = layer(out_l4)
        return out_l1, out_l2, out_l3, out_l4


class PSPModule(nn.Module):
    def __init__(self, features, out_features=1024, sizes=(1, 2, 4, 8)):
        super().__init__()
        self.stages = nn.ModuleList(C(features, features, 3, 1, groups=features) for _ in sizes)
        self.project = CBR(features * (len(sizes) + 1), out_features, 1, 1)

    def forward(self, feats):
        h, w = feats.shape[-2:]
        out = [feats]
        for stage in self.stages:
            feats = F.avg_pool2d(feats, kernel_size=3, stride=2, padding=1)
            out.append(F.interpolate(stage(feats), size=(h, w), mode='bilinear', align_corners=True))
        return self.project(torch.cat(out, 1))


def _up2(x):
    return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)


@register_model('espnetv2_orig')
class ESPNetv2Orig(nn.Module):
    """EESPNet_Seg. Evaluation returns the final logits; training returns [level-3 output, final]."""

    def __init__(self, num_classes: int = 1, in_channels: int = 3, s: float = 1.25):
        super().__init__()
        self.net = EESPNetEncoder(s, in_channels)
        c = self.net.config
        p = 0.1 if s <= 0.5 else 0.2
        self.proj_L4_C = CBR(c[3], c[2], 1, 1)
        psp = 2 * c[2]
        self.pspMod = nn.Sequential(EESP(psp, psp // 2, stride=1, k=4, r_lim=7), PSPModule(psp // 2, psp // 2))
        self.project_l3 = nn.Sequential(nn.Dropout2d(p=p), C(psp // 2, num_classes, 1, 1))
        self.act_l3 = BR(num_classes)
        self.project_l2 = CBR(c[1] + num_classes, num_classes, 1, 1)
        self.project_l1 = nn.Sequential(nn.Dropout2d(p=p), C(c[0] + num_classes, num_classes, 1, 1))

    def forward(self, x):
        out_l1, out_l2, out_l3, out_l4 = self.net(x)
        merged_l3 = self.pspMod(torch.cat([out_l3, _up2(self.proj_L4_C(out_l4))], 1))
        l3_before_act = self.project_l3(merged_l3)
        merge_l2 = self.project_l2(torch.cat([out_l2, _up2(self.act_l3(l3_before_act))], 1))
        merge_l1 = self.project_l1(torch.cat([out_l1, _up2(merge_l2)], 1))
        out = _up2(merge_l1)
        if self.training:
            return [_up2(_up2(_up2(l3_before_act))), out]       # hierarchicalUpsample, factor 3
        return out
