"""Architecture tests (CPU): shapes, outputs, weight sharing, exchange, fusion, CCA, dead code, L1 selection."""
import pytest
import torch
import torch.nn as nn

from models import UDFNet
from models.fep import Exchange
from models.fusion import energy_score, dynamic_fusion
from models.criss_cross_attention import CrissCrossAttention
from training.losses import bn2_slim_params, l1_sparsity

DIMS = {"trento": (63, 1, 6), "augsburg": (180, 4, 7), "berlin": (244, 4, 8)}


@pytest.mark.parametrize("name", list(DIMS))
@pytest.mark.parametrize("patch", [7, 9, 11])
def test_forward_shapes(name, patch):
    L, R, K = DIMS[name]
    torch.manual_seed(0)
    m = UDFNet(L, R, num_classes=K).eval()
    with torch.no_grad():
        out = m(torch.randn(4, L, patch, patch), torch.randn(4, R, patch, patch))
    assert len(out) == 5
    fused, hl, sl, hc, sc = out
    assert fused.shape == hl.shape == sl.shape == (4, K)
    assert hc.shape == sc.shape == (4,)
    assert all(torch.isfinite(t).all() for t in out)


def test_wrong_modality_channels_raise():
    m = UDFNet(63, 1, num_classes=6)
    with pytest.raises(RuntimeError):
        m(torch.randn(2, 62, 11, 11), torch.randn(2, 1, 11, 11))
    with pytest.raises(RuntimeError):
        m(torch.randn(2, 63, 11, 11), torch.randn(2, 4, 11, 11))


def test_intermediate_shapes_patch11():
    m = UDFNet(63, 1, num_classes=6).eval()
    seen = {}
    for name in ("ccnet", "Attention", "SCConv"):
        getattr(m, name).register_forward_hook(lambda mod, i, o, n=name: seen.setdefault(n, []).append(o.shape))
    m.classifier.fc1.register_forward_hook(lambda mod, i, o: seen.setdefault("fc1", []).append(o.shape))
    with torch.no_grad():
        m(torch.randn(2, 63, 11, 11), torch.randn(2, 1, 11, 11))
    assert seen["ccnet"] == [torch.Size([2, 128, 9, 9])] * 2          # 11 -> 9 by the unpadded 3x3 conv
    assert seen["Attention"] == [torch.Size([2, 128, 9, 9])] * 2
    assert seen["SCConv"] == [torch.Size([2, 256, 9, 9])] * 2
    assert seen["fc1"] == [torch.Size([2, 128])] * 2


def test_shared_modules_called_once_per_modality():
    """CCA, External attention, SCConv and the classifier are single shared modules applied to both branches."""
    m = UDFNet(63, 1, num_classes=6).eval()
    calls = {"ccnet": 0, "Attention": 0, "SCConv": 0, "classifier": 0}
    for n in calls:
        getattr(m, n).register_forward_hook(lambda *a, n=n: calls.__setitem__(n, calls[n] + 1))
    with torch.no_grad():
        m(torch.randn(2, 63, 11, 11), torch.randn(2, 1, 11, 11))
    assert calls == {"ccnet": 2, "Attention": 2, "SCConv": 2, "classifier": 2}


def test_gamma_init_zero_and_alpha_dead():
    m = UDFNet(63, 1, num_classes=6)
    assert m.ccnet.gamma.item() == 0.0
    out = m(torch.randn(4, 63, 11, 11), torch.randn(4, 1, 11, 11))
    (out[0].sum() + out[1].sum() + out[2].sum() + out[3].sum()).backward()
    assert m.alpha.grad is None                 # dead code in the original: alpha never gets a gradient
    assert m.ccnet.gamma.grad is not None


def test_exchange_swaps_low_scale_channels():
    bn = [nn.BatchNorm2d(4), nn.BatchNorm2d(4)]
    with torch.no_grad():
        bn[0].weight[:] = torch.tensor([1.0, 0.01, 1.0, 1.0])     # channel 1 of modality 0 below threshold
        bn[1].weight[:] = torch.tensor([1.0, 1.0, -0.001, 1.0])   # channel 2 of modality 1 below threshold (|.|)
    a, b = torch.randn(2, 4, 3, 3), torch.randn(2, 4, 3, 3)
    x1, x2 = Exchange()([a, b], bn, 0.02)
    assert torch.equal(x1[:, 1], b[:, 1]) and torch.equal(x1[:, [0, 2, 3]], a[:, [0, 2, 3]])
    assert torch.equal(x2[:, 2], a[:, 2]) and torch.equal(x2[:, [0, 1, 3]], b[:, [0, 1, 3]])


def test_exchange_inactive_at_init():
    m = UDFNet(63, 1, num_classes=6)
    for blk in m.layer:
        for bn in blk.bn2_list:
            assert (bn.weight.abs() >= 0.02).all()   # BN scales start at 1 -> no exchange until they shrink


def test_fusion_formula():
    torch.manual_seed(0)
    h, s = torch.randn(5, 6) * 3, torch.randn(5, 6) * 3
    fused, hc, sc = dynamic_fusion(h, s)
    assert torch.allclose(hc, torch.logsumexp(h, 1) / 10, atol=1e-6)
    assert torch.allclose(fused, h * hc[:, None] + s * sc[:, None])
    # conf is detached inside the fusion, but not in the returned confidences
    h.requires_grad_(True)
    fused, hc, _ = dynamic_fusion(h, s)
    g_fused = torch.autograd.grad(fused.sum(), h, retain_graph=True)[0]
    assert torch.allclose(g_fused, hc.detach()[:, None].expand_as(h))
    assert hc.requires_grad


def test_energy_matches_logsumexp_and_overflow_threshold():
    """Plain log(sum(exp)) is kept for fidelity: equal to logsumexp in the normal range, overflows above ~88."""
    x = torch.linspace(-80, 80, 60).reshape(10, 6)
    assert torch.allclose(energy_score(x), torch.logsumexp(x, 1), rtol=1e-6, atol=1e-5)
    assert torch.isinf(energy_score(torch.full((1, 6), 89.0))).all()


def test_cca_attends_to_row_and_column_only():
    """With gamma = 1, perturbing a pixel outside the row/column of position p must not change output at p."""
    torch.manual_seed(0)
    cca = CrissCrossAttention(16).eval()
    with torch.no_grad():
        cca.gamma.fill_(1.0)
        x = torch.randn(1, 16, 5, 5)
        y = x.clone(); y[0, :, 4, 4] += 10.0                  # pixel (4,4)
        o1, o2 = cca(x), cca(y)
    assert torch.allclose(o1[0, :, 0, 0], o2[0, :, 0, 0])     # (0,0) shares neither row nor column with (4,4)
    assert not torch.allclose(o1[0, :, 4, 0], o2[0, :, 4, 0])  # (4,0) shares the row


def test_l1_selection_matches_asyffnet_rule():
    m = UDFNet(63, 1, num_classes=6)
    sizes = [t.numel() for t in bn2_slim_params(m)]
    # bn2 weights in order: layer.0.bn2.bn_0 (64) -> first half, layer.0.bn2.bn_1 (64) -> second half,
    # layer.1.bn2.bn_0 (1) -> first half (empty), layer.1.bn2.bn_1 (1) -> second half (1 element)
    assert sizes == [32, 32, 0, 1]
    assert torch.isclose(l1_sparsity(m), torch.tensor(65.0))   # BN weights initialised to 1
