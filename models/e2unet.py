"""E(2)-U-Net of Ghyselinck et al., "On the effectiveness of rotation-equivariance in U-Net: a benchmark for image
segmentation" (arXiv 2412.09182), rewritten with e2cnn from the UNet_e2cnn class of the authors' code
(github.com/RobGhys/seg-equi-architectures, src/U-Net) in its 'pure' mode with bilinear upsampling:

- every block is (R2Conv 9x9 -> InnerBatchNorm -> ReLU) x 2 on regular fields of the rotation group C_N;
- the encoder has one block on the RGB input, then four blocks that each follow an anti-aliased average pooling
  (Gaussian blur, sigma 0.66);
- the decoder has four blocks that each follow a bilinear upsampling and the concatenation with the skip features;
  the first convolution of each halves the number of fields;
- group pooling over the rotations and a 1x1 convolution give the logits.

The numbers of fields follow the authors' rule ceil(c / lambda / 2) * 2 for c = 64, 128, 256, 512, 1024, with the
deepest one halved. lambda is chosen so that the network has about as many trainable parameters as PolypOrient
(873,479 for C8, 903,891 for C4, against 873,844). It is trained with the common recipe of this repository.

One change from the authors' code: their blur has stride 2, so it samples its 5x5 windows at even positions only.
On an input of even size, a 90-degree turn moves the windows to odd positions, and the network is then not
equivariant to that turn even though each layer is. Here the blur has stride 1 and a 2x2 average pooling follows,
which keeps the windows centred: the network is equivariant to 90-degree turns of inputs whose sides are multiples
of 16, as the layers are. E2UNet(centred=False) is the authors' pooling.

export() gives the same network as plain PyTorch layers, without e2cnn, for timing and deployment.
"""
import copy
import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from e2cnn import gspaces, nn as enn

from models import register_model

KERNEL = 9
SIGMA = 0.66
LAMBDA = {8: 25.0, 4: 17.0}


def widths(lbda):
    c = [math.ceil(base / lbda / 2.) * 2 for base in (64, 128, 256, 512, 1024)]
    return c[:4] + [c[4] // 2], [c[3] // 2, c[2] // 2, c[1] // 2, c[0]]


class R2Conv(enn.R2Conv):
    """e2cnn's R2Conv, except that the filter it expands for eval mode is detached from autograd, stays out of the
    state dict and is expanded again after a state dict is loaded: the keys do not depend on the mode, the filter
    always matches the weights, and the model can be copied in eval mode."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_load_state_dict_post_hook(R2Conv._expand_again)
        self.train(self.training)                   # drops the empty filter that e2cnn registers at construction

    def train(self, mode=True):
        super().train(mode)
        for name in ('filter', 'expanded_bias'):
            if self._buffers.get(name) is not None:       # eval mode: a constant, outside autograd
                self._buffers[name] = self._buffers[name].detach()
                self._non_persistent_buffers_set.add(name)
        return self

    @staticmethod
    def _expand_again(module, incompatible_keys):
        if not module.training:
            module.train(True)
            module.train(False)


def match(x, size):
    """Pads (or crops) the upsampled features to the size of the skip features; a no-op for sizes that are
    multiples of 16, which are the only ones of the common recipe."""
    dy, dx = size[0] - x.shape[-2], size[1] - x.shape[-1]
    return F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2]) if dy or dx else x


class DoubleConv(enn.EquivariantModule):
    def __init__(self, in_type, fields, mid=None, k=KERNEL):
        super().__init__()
        gspace = in_type.gspace
        mid_type = enn.FieldType(gspace, (mid or fields) * [gspace.regular_repr])
        self.in_type = in_type
        self.out_type = enn.FieldType(gspace, fields * [gspace.regular_repr])
        self.body = enn.SequentialModule(
            R2Conv(in_type, mid_type, k, padding=k // 2, bias=False), enn.InnerBatchNorm(mid_type),
            enn.ReLU(mid_type, inplace=True),
            R2Conv(mid_type, self.out_type, k, padding=k // 2, bias=False), enn.InnerBatchNorm(self.out_type),
            enn.ReLU(self.out_type, inplace=True))

    def forward(self, x):
        return self.body(x)

    def evaluate_output_shape(self, input_shape):
        return self.body.evaluate_output_shape(input_shape)

    def export(self):
        return self.body.export()


def pooling(in_type, centred):
    if centred:
        return [enn.PointwiseAvgPoolAntialiased(in_type, sigma=SIGMA, stride=1), enn.PointwiseAvgPool(in_type, 2)]
    return [enn.PointwiseAvgPoolAntialiased(in_type, sigma=SIGMA, stride=2)]


def plain_pooling(layer):
    if isinstance(layer, enn.PointwiseAvgPoolAntialiased):
        return Blur(layer)
    return nn.AvgPool2d(layer.kernel_size, layer.stride, layer.padding, layer.ceil_mode)


class Down(enn.EquivariantModule):
    def __init__(self, in_type, fields, k=KERNEL, centred=True):
        super().__init__()
        self.in_type = in_type
        self.pool = enn.SequentialModule(*pooling(in_type, centred))
        self.conv = DoubleConv(in_type, fields, k=k)
        self.out_type = self.conv.out_type

    def forward(self, x):
        return self.conv(self.pool(x))

    def evaluate_output_shape(self, input_shape):
        return self.conv.evaluate_output_shape(self.pool.evaluate_output_shape(input_shape))

    def export(self):
        return nn.Sequential(*map(plain_pooling, self.pool.children()), self.conv.export())


class Up(enn.EquivariantModule):
    def __init__(self, below, skip, fields, k=KERNEL):
        super().__init__()
        self.in_type = below
        self.up = enn.R2Upsampling(below, scale_factor=2)
        self.conv = DoubleConv(skip + below, fields, mid=(len(skip) + len(below)) // 2, k=k)
        self.out_type = self.conv.out_type

    def forward(self, x, skip):
        x = self.up(x)
        x = enn.GeometricTensor(match(x.tensor, skip.shape[-2:]), x.type)
        return self.conv(enn.tensor_directsum([skip, x]))

    def evaluate_output_shape(self, input_shape):
        raise NotImplementedError


class Blur(nn.Module):
    """The anti-aliased average pooling as a fixed depthwise convolution (a buffer, not a parameter)."""

    def __init__(self, pool):
        super().__init__()
        self.register_buffer('filter', pool.filter.detach().clone())
        self.stride, self.padding = pool.stride, pool.padding

    def forward(self, x):
        return F.conv2d(x, self.filter, stride=self.stride, padding=self.padding, groups=x.shape[1])


class GroupMax(nn.Module):
    def __init__(self, rotations):
        super().__init__()
        self.rotations = rotations

    def forward(self, x):
        return x.view(x.shape[0], -1, self.rotations, *x.shape[-2:]).amax(2)


def profiling_custom_ops():
    """thop rules for the layers that call functional operations, with the conventions thop uses for the plain
    layers they stand for (convolution: output elements x input channels / groups x kernel area; average pooling:
    1 per output element; bilinear upsampling: 11 per output element). Batch normalisation is counted by thop's
    own rule for the BatchNorm3d inside InnerBatchNorm, and the poolings over rotations count zero, as max pooling
    does."""
    tensor = lambda t: t.tensor if isinstance(t, enn.GeometricTensor) else t

    def conv(module, inputs, output):
        module.total_ops += torch.DoubleTensor([tensor(output).numel() * tensor(inputs[0]).shape[1]
                                                * module.kernel_size ** 2])

    def blur(module, inputs, output):
        module.total_ops += torch.DoubleTensor([tensor(output).numel() * module.filter[0, 0].numel()])

    def average(module, inputs, output):
        module.total_ops += torch.DoubleTensor([tensor(output).numel()])

    def upsample(module, inputs, output):
        module.total_ops += torch.DoubleTensor([11 * tensor(output).numel()])

    return {R2Conv: conv, enn.PointwiseAvgPoolAntialiased: blur, Blur: blur, enn.PointwiseAvgPool: average,
            enn.R2Upsampling: upsample}


class E2UNet(nn.Module):
    strict_checkpoint_loading = True

    def __init__(self, rotations=8, lbda=None, k=KERNEL, centred=True):
        super().__init__()
        self.rotations, self.lbda = rotations, LAMBDA[rotations] if lbda is None else lbda
        self.checkpoint_architecture = f'e2unet.v1.c{rotations}' + ('' if centred else '.strided')
        gspace = gspaces.Rot2dOnR2(N=rotations)
        regular = lambda n: enn.FieldType(gspace, n * [gspace.regular_repr])
        self.in_type = enn.FieldType(gspace, 3 * [gspace.trivial_repr])
        self.encoder_fields, self.decoder_fields = enc, dec = widths(self.lbda)
        self.inc = DoubleConv(self.in_type, enc[0], k=k)
        self.downs = nn.ModuleList(Down(regular(a), b, k, centred) for a, b in zip(enc[:-1], enc[1:]))
        below, ups = enc[-1], []
        for skip, fields in zip(reversed(enc[:-1]), dec):
            ups.append(Up(regular(below), regular(skip), fields, k=k))
            below = fields
        self.ups = nn.ModuleList(ups)
        self.pool = enn.GroupPooling(regular(dec[-1]))
        self.head = nn.Conv2d(dec[-1], 1, 1)

    def forward(self, x):
        skips = [self.inc(enn.GeometricTensor(x, self.in_type))]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = skips.pop()
        for up in self.ups:
            x = up(x, skips.pop())
        return self.head(self.pool(x).tensor)

    profiling_custom_ops = staticmethod(profiling_custom_ops)

    def export(self):
        """The network as plain PyTorch layers with the current weights and statistics, in eval mode; this model
        keeps its own mode."""
        training = self.training
        plain = ExportedE2UNet(self)
        self.train(training)
        return plain


class ExportedE2UNet(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.inc = copy.deepcopy(net.inc.export())
        self.downs = nn.ModuleList(copy.deepcopy(down.export()) for down in net.downs)
        self.ups = nn.ModuleList(copy.deepcopy(up.up.export()) for up in net.ups)
        self.convs = nn.ModuleList(copy.deepcopy(up.conv.export()) for up in net.ups)
        self.pool = GroupMax(net.rotations)
        self.head = copy.deepcopy(net.head)
        self.eval()

    def forward(self, x):
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = skips.pop()
        for up, conv in zip(self.ups, self.convs):
            skip = skips.pop()
            x = conv(torch.cat([skip, match(up(x), skip.shape[-2:])], 1))
        return self.head(self.pool(x))

    profiling_custom_ops = staticmethod(profiling_custom_ops)


register_model('e2unet')(partial(E2UNet, 8))
register_model('e2unet_c4')(partial(E2UNet, 4))
