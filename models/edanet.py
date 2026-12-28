import torch
import torch.nn as nn
import torch.nn.functional as F
from models import register_model

class DownsamplerBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        if out_channels > in_channels:
            conv_out = out_channels - in_channels
            self.conv = nn.Conv2d(in_channels, conv_out, kernel_size=3, stride=2, padding=1, bias=False)
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.pool_proj = nn.Identity()
        else:
            conv_out = out_channels // 2
            pool_out = out_channels - conv_out
            self.conv = nn.Conv2d(in_channels, conv_out, kernel_size=3, stride=2, padding=1, bias=False)
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.pool_proj = nn.Conv2d(in_channels, pool_out, kernel_size=1, bias=False)

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv(x)
        p = self.pool_proj(self.pool(x))
        out = torch.cat([c, p], dim=1)
        return self.relu(self.bn(out))

class EDAModule(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int = 40, dilation: int = 1, dropout_prob: float = 0.05):
        super().__init__()
        pad = dilation
        self.conv1 = nn.Conv2d(in_channels, growth_rate, kernel_size=(3, 1), padding=(pad, 0), dilation=(dilation, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(growth_rate)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(growth_rate, growth_rate, kernel_size=(1, 3), padding=(0, pad), dilation=(1, dilation), bias=False)
        self.bn2 = nn.BatchNorm2d(growth_rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(p=dropout_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.relu2(self.bn2(self.conv2(out)))
        out = self.dropout(out)
        return torch.cat([x, out], dim=1)

class EDABlock(nn.Module):
    def __init__(self, in_channels: int, num_modules: int, growth_rate: int = 40, dilations: list = None):
        super().__init__()
        if dilations is None:
            dilations = [1] * num_modules

        modules = []
        cur_ch = in_channels
        for i in range(num_modules):
            d = dilations[i] if i < len(dilations) else 1
            m = EDAModule(cur_ch, growth_rate=growth_rate, dilation=d)
            modules.append(m)
            cur_ch += growth_rate

        self.layers = nn.ModuleList(modules)
        self.out_channels = cur_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for m in self.layers:
            x = m(x)
        return x

@register_model('edanet')
class EDANet(nn.Module):
    def __init__(self, num_classes: int = 1, in_channels: int = 3):
        super().__init__()
        self.down1 = DownsamplerBlock(in_channels, 16)
        self.down2 = DownsamplerBlock(16, 64)

        self.eda1 = EDABlock(64, num_modules=5, growth_rate=40, dilations=[1, 1, 1, 2, 2])

        self.down3 = DownsamplerBlock(self.eda1.out_channels, 128)

        self.eda2 = EDABlock(128, num_modules=8, growth_rate=40, dilations=[2, 2, 4, 4, 8, 8, 14, 14])

        self.classifier = nn.Sequential(
            nn.Conv2d(self.eda2.out_channels, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_size = x.shape[2:]

        out = self.down1(x)
        out = self.down2(out)
        out = self.eda1(out)
        out = self.down3(out)
        out = self.eda2(out)

        logits = self.classifier(out)
        logits = F.interpolate(logits, size=orig_size, mode='bilinear', align_corners=False)
        return logits
