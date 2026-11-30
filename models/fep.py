"""Feature Extraction and Propagation (FEP) building blocks.

Faithful port of the released UDFNet code (`UDFNet-Original/models/ClassifierNet.py`), which itself inherits these
blocks from AsyFFNet (Li et al., IEEE TNNLS 2023). Paper: Sec. 3.1, Eq. (8), Fig. 1.

Fidelity notes (see docs/PHASE1_AUDIT.md, Sec. B.2 / H.5):
* Every operation, layer hyper-parameter and attribute name is identical to the original, so that
  ``state_dict`` keys are interchangeable with the original ``Netqmf``.
* ``Bottleneck.midplane = planes // expansion``. ``UDFNet._make_layer`` passes ``expansion=planes`` to every block
  after the first, giving those blocks a 1-channel bottleneck. This quirk is preserved deliberately: it is part of the
  released model that reproduces the paper's Table 9 parameter counts.
* ``conv3x3`` (padding 0) from the original is not ported because ``Netqmf`` never instantiates it.
"""
import torch
import torch.nn as nn


class ModuleParallel(nn.Module):
    """Applies ONE module (shared weights) to every element of a list of tensors (one per modality)."""

    def __init__(self, module):
        super(ModuleParallel, self).__init__()
        self.module = module

    def forward(self, x_parallel):
        return [self.module(x) for x in x_parallel]


class BatchNorm2dParallel(nn.Module):
    """One independent BatchNorm2d per modality (attributes ``bn_0``, ``bn_1``, ...)."""

    def __init__(self, num_features, num_parallel):
        super(BatchNorm2dParallel, self).__init__()
        for i in range(num_parallel):
            setattr(self, 'bn_' + str(i), nn.BatchNorm2d(num_features))

    def forward(self, x_parallel):
        return [getattr(self, 'bn_' + str(i))(x) for i, x in enumerate(x_parallel)]


def conv3x3_p(in_planes, out_planes, stride=1, bias=False):
    "3x3 convolution with padding (shared across modalities)"
    return ModuleParallel(nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=bias))


def conv1x1(in_planes, out_planes, stride=1, bias=False):
    "1x1 convolution (shared across modalities)"
    return ModuleParallel(nn.Conv2d(in_planes, out_planes, kernel_size=1,
                                    stride=stride, padding=0, bias=bias))


class Exchange(nn.Module):
    """Asymmetric feature propagation (paper Sec. 3.1): a channel whose BN scale |gamma| is below ``bn_threshold``
    is replaced by the same channel of the other modality. Two-modality version, exactly as released."""

    def __init__(self):
        super(Exchange, self).__init__()

    def forward(self, x, bn, bn_threshold):
        bn1, bn2 = bn[0].weight.abs(), bn[1].weight.abs()
        x1, x2 = torch.zeros_like(x[0]), torch.zeros_like(x[1])
        x1[:, bn1 >= bn_threshold] = x[0][:, bn1 >= bn_threshold]
        x1[:, bn1 < bn_threshold] = x[1][:, bn1 < bn_threshold]
        x2[:, bn2 >= bn_threshold] = x[1][:, bn2 >= bn_threshold]
        x2[:, bn2 < bn_threshold] = x[0][:, bn2 < bn_threshold]
        return [x1, x2]


class Bottleneck(nn.Module):
    """Residual block with weights shared across modalities and per-modality BN; channel exchange after bn2."""

    def __init__(self, planes, expansion, num_parallel, bn_threshold, stride=1):
        super(Bottleneck, self).__init__()
        self.midplane = planes // expansion
        self.conv1 = conv1x1(planes, self.midplane)
        self.bn1 = BatchNorm2dParallel(self.midplane, num_parallel)
        self.conv2 = conv3x3_p(self.midplane, self.midplane, stride=stride)
        self.bn2 = BatchNorm2dParallel(self.midplane, num_parallel)
        self.conv3 = conv1x1(self.midplane, planes)
        self.bn3 = BatchNorm2dParallel(planes, num_parallel)

        self.relu = ModuleParallel(nn.ReLU(inplace=True))
        self.num_parallel = num_parallel
        self.exchange = Exchange()
        self.bn_threshold = bn_threshold
        # plain Python list (not registered) -- same as the original
        self.bn2_list = []
        for module in self.bn2.modules():
            if isinstance(module, nn.BatchNorm2d):
                self.bn2_list.append(module)

    def forward(self, x):
        residual = x
        out = x
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.exchange(out, self.bn2_list, self.bn_threshold)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = [out[l] + residual[l] for l in range(self.num_parallel)]
        out = self.relu(out)

        return out
