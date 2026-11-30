"""Criss-Cross Attention (CCA) -- global feature association (paper Sec. 3.2, Fig. 2).

Faithful port of the released ``CrissCrossAttention`` (itself the reference CCNet implementation, Huang et al.).

What the released code implements (and therefore what this module implements):
* query/key: 1x1 conv C -> C//8 (with bias); value: 1x1 conv C -> C (with bias)
* single head, no positional encodings, no sqrt(d_k) scaling, no LayerNorm
* the H-branch self position is masked with -inf, so each position attends to 2S-1 positions (paper Eq. 12)
* output = gamma * (out_H + out_W) + x, with learnable gamma initialised to 0 (the paper's eta, Eq. 15)

The paper's text (Eqs. 10-11, 13, 15) additionally describes multi-head attention, learnable positional encodings,
sqrt(d_k) scaling and LayerNorm. These are NOT in the released code nor in Fig. 2, and are not implemented here
(decision recorded in docs/PHASE1_AUDIT.md, Sec. C and "Decisions").

Implementation-only change: the original ``INF`` calls ``.cuda()``; here the mask is created on the input's device.
The values are identical (float32 -inf on the diagonal). The original defines the class twice, identically; it is
defined once here.
"""
import torch
import torch.nn as nn
from torch.nn import Softmax


def INF(B, H, W, device=None):
    return -torch.diag(torch.tensor(float("inf"), device=device).repeat(H), 0).unsqueeze(0).repeat(B * W, 1, 1)


class CrissCrossAttention(nn.Module):
    """ Criss-Cross Attention Module"""

    def __init__(self, in_dim):
        super(CrissCrossAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.softmax = Softmax(dim=3)
        self.INF = INF
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        m_batchsize, _, height, width = x.size()
        proj_query = self.query_conv(x)
        proj_query_H = proj_query.permute(0, 3, 1, 2).contiguous().view(m_batchsize * width, -1, height).permute(0, 2, 1)
        proj_query_W = proj_query.permute(0, 2, 1, 3).contiguous().view(m_batchsize * height, -1, width).permute(0, 2, 1)
        proj_key = self.key_conv(x)
        proj_key_H = proj_key.permute(0, 3, 1, 2).contiguous().view(m_batchsize * width, -1, height)
        proj_key_W = proj_key.permute(0, 2, 1, 3).contiguous().view(m_batchsize * height, -1, width)
        proj_value = self.value_conv(x)
        proj_value_H = proj_value.permute(0, 3, 1, 2).contiguous().view(m_batchsize * width, -1, height)
        proj_value_W = proj_value.permute(0, 2, 1, 3).contiguous().view(m_batchsize * height, -1, width)
        energy_H = (torch.bmm(proj_query_H, proj_key_H) + self.INF(m_batchsize, height, width, x.device)).view(
            m_batchsize, width, height, height).permute(0, 2, 1, 3)
        energy_W = torch.bmm(proj_query_W, proj_key_W).view(m_batchsize, height, width, width)
        concate = self.softmax(torch.cat([energy_H, energy_W], 3))

        att_H = concate[:, :, :, 0:height].permute(0, 2, 1, 3).contiguous().view(m_batchsize * width, height, height)
        att_W = concate[:, :, :, height:height + width].contiguous().view(m_batchsize * height, width, width)
        out_H = torch.bmm(proj_value_H, att_H.permute(0, 2, 1)).view(m_batchsize, width, -1, height).permute(0, 2, 3, 1)
        out_W = torch.bmm(proj_value_W, att_W.permute(0, 2, 1)).view(m_batchsize, height, -1, width).permute(0, 2, 1, 3)
        return self.gamma * (out_H + out_W) + x
