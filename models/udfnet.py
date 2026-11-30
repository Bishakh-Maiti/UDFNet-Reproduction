"""UDFNet -- faithful port of the released ``Netqmf`` (UDFNet-Original/models/ClassifierNet.py).

Data flow (audit Sec. B.2), for a batch of patches x_hsi (B, L, S, S) and x_rad (B, R, S, S):

    conv_00 / conv_11   1x1 conv + BN + ReLU per modality (unshared)            -> (B, 128, S, S) each
    conv1 + bn1 + relu  shared 3x3 conv (padding 0) + per-modality BN + ReLU     -> (B, 128, S-2, S-2)
    layer               2 shared Bottlenecks with per-modality BN + channel exchange
    [alpha / ens]       dead code kept from the original (computed, never used, no gradient)
    ccnet               shared Criss-Cross Attention (per modality)
    Attention, SCConv   shared External Attention + SCConv (inherited from AsyFFNet) -> (B, 256, S-2, S-2)
    classifier          shared GAP + FC 256->128 -> ReLU -> FC 128->K           -> logits per modality
    fusion              fused = sum_m logits_m * (logsumexp(logits_m)/10).detach()

Returns ``(hsi_sar_logits, hsi_logits, sar_logits, hsi_conf0, sar_conf0)`` exactly like the original.

Fidelity guarantees (verified by tests/test_equivalence_original.py and scripts/verify_against_original.py):
identical submodule names, registration order, parameter names/shapes and forward operations, so an original
``state_dict`` loads with ``strict=True`` and produces identical outputs. ``CrissCrossAttention(128)`` is
hard-coded to 128 channels as in the original (it equals ``hidden_size`` in every released configuration).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fep import Bottleneck, BatchNorm2dParallel, ModuleParallel
from .criss_cross_attention import CrissCrossAttention
from .calibration import External_attention, SCConv
from .classification_head import Classifier
from .fusion import dynamic_fusion


class UDFNet(nn.Module):
    def __init__(self, hsi_channels, sar_channels, hidden_size=128, block=Bottleneck, num_parallel=2,
                 num_reslayer=2, num_classes=7, bn_threshold=2e-2):
        self.planes = hidden_size
        self.num_parallel = num_parallel
        self.expansion = 2

        super(UDFNet, self).__init__()

        self.conv_00 = nn.Sequential(nn.Conv2d(hsi_channels, hidden_size, 1, bias=False),
                                     nn.BatchNorm2d(hidden_size))
        self.conv_11 = nn.Sequential(nn.Conv2d(sar_channels, hidden_size, 1, bias=False),
                                     nn.BatchNorm2d(hidden_size))

        self.conv1 = ModuleParallel(nn.Conv2d(hidden_size, hidden_size, kernel_size=3, stride=1, padding=0, bias=False))
        self.bn1 = BatchNorm2dParallel(hidden_size, num_parallel)
        self.relu = ModuleParallel(nn.ReLU(inplace=True))
        self.layer = self._make_layer(block, hidden_size, num_reslayer, bn_threshold)

        self.classifier = Classifier(hidden_size, num_classes)
        self.Attention = External_attention(hidden_size)
        self.SCConv = SCConv(hidden_size, hidden_size)
        self.alpha = nn.Parameter(torch.ones(num_parallel, requires_grad=True))
        self.register_parameter('alpha', self.alpha)
        self.ccnet = CrissCrossAttention(128)

    def _make_layer(self, block, planes, num_blocks, bn_threshold, stride=1):
        layers = []
        layers.append(block(planes, self.expansion, self.num_parallel, bn_threshold, stride))
        for i in range(1, num_blocks):
            # NOTE: passes `planes` as the expansion argument -> midplane = planes // planes = 1 (released quirk)
            layers.append(block(planes, planes, self.num_parallel, bn_threshold))
        return nn.Sequential(*layers)

    def forward(self, x, y):
        x = F.relu(self.conv_00(x)).unsqueeze(0)
        y = F.relu(self.conv_11(y)).unsqueeze(0)
        x = torch.cat((x, y), 0)
        x = self.relu(self.bn1(self.conv1(x)))
        out = self.layer(x)

        # Dead code retained from the original: ``ens`` is appended but never used; ``alpha`` receives no gradient.
        ens = 0
        alpha_soft = F.softmax(self.alpha, dim=0)
        for l in range(self.num_parallel):
            ens += alpha_soft[l] * out[l].detach()
        out.append(ens)

        hsi = self.ccnet(out[0])
        sar = self.ccnet(out[1])
        hsi_logits = self.classifier(self.SCConv(self.Attention(hsi)))
        sar_logits = self.classifier(self.SCConv(self.Attention(sar)))

        hsi_sar_logits, hsi_conf0, sar_conf0 = dynamic_fusion(hsi_logits, sar_logits)
        return hsi_sar_logits, hsi_logits, sar_logits, hsi_conf0, sar_conf0


def build_model(dataset_cfg, model_cfg):
    """Build UDFNet from the ``dataset`` and ``model`` sections of a config."""
    return UDFNet(hsi_channels=int(dataset_cfg["hsi_bands"]),
                  sar_channels=int(dataset_cfg["radar_bands"]),
                  hidden_size=int(model_cfg.get("hidden_size", 128)),
                  block=Bottleneck,
                  num_parallel=int(model_cfg.get("num_parallel", 2)),
                  num_reslayer=int(model_cfg.get("num_reslayer", 2)),
                  num_classes=int(dataset_cfg["num_classes"]),
                  bn_threshold=float(model_cfg.get("bn_threshold", 2e-2)))
