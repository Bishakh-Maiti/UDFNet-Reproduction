"""Feature-calibration blocks applied after CCA in the released UDFNet code: External Attention and SCConv.

Neither block is mentioned in the UDFNet paper's text or figures. Both exist in the AsyFFNet baseline code
(on which the paper says FEP is "directly constructed") and in the released UDFNet code, where they are applied,
with weights shared across modalities, between CCA and the classifier:
    logits_m = Classifier(SCConv(External_attention(CCA(z_m))))
Together they hold 665,472 of the 931,514 Trento parameters, so they are required to reproduce the paper's
Table 9 parameter counts. Ported verbatim (audit Sec. B.2 items 6-7, Sec. C).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SCConv(nn.Module):
    """Self-calibrated convolution; output has 2*planes channels (concatenation of two branches)."""

    def __init__(self, inplanes, planes, pooling_r=2):
        super(SCConv, self).__init__()

        self.k1 = nn.Sequential(nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False),
                                nn.BatchNorm2d(planes), )
        self.k2 = nn.Sequential(nn.AvgPool2d(kernel_size=pooling_r, stride=pooling_r),
                                nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False),
                                nn.BatchNorm2d(planes), )
        self.k3 = nn.Sequential(nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False),
                                nn.BatchNorm2d(planes), )
        self.k4 = nn.Sequential(nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False),
                                nn.BatchNorm2d(planes), )
        self.conv1_a = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1_a = nn.BatchNorm2d(planes)
        self.conv1_b = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1_b = nn.BatchNorm2d(planes)

    def forward(self, x):
        out_a = self.conv1_a(x)
        identity = out_a
        out_a = self.bn1_a(out_a)
        out_b = self.conv1_b(x)
        out_b = self.bn1_b(out_b)
        out_a = F.relu(out_a)
        out_b = F.relu(out_b)

        out = torch.sigmoid(torch.add(identity, F.interpolate(self.k2(out_a), identity.size()[2:])))
        out = torch.mul(self.k3(out_a), out)
        out1 = self.k4(out)
        out2 = self.k1(out_b)
        out = torch.cat((out1, out2), 1)
        return out


class External_attention(nn.Module):
    """External attention (two 1-D linear memories, double normalisation) with residual + ReLU."""

    def __init__(self, c):
        super(External_attention, self).__init__()

        self.conv1 = nn.Conv2d(c, c, 1)
        self.k = c // 4
        self.linear_0 = nn.Conv1d(c, self.k, 1, bias=False)
        self.linear_1 = nn.Conv1d(self.k, c, 1, bias=False)
        self.conv2 = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c))

        self.relu = nn.ReLU()

    def forward(self, x):
        idn = x
        x = self.conv1(x)
        b, c, h, w = x.size()
        x = x.view(b, c, h * w)
        attn = self.linear_0(x)
        attn = F.softmax(attn, dim=-1)
        attn = attn / (1e-9 + attn.sum(dim=1, keepdims=True))
        x = self.linear_1(attn)
        x = x.view(b, c, h, w)
        x = self.conv2(x)
        x = x + idn
        x = self.relu(x)
        return x
