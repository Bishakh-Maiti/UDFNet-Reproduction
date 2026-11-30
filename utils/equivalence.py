"""Numerical equivalence checks between this reproduction and the ORIGINAL released code (read-only import).

* ``check_model``: parameter names/shapes identical; original ``state_dict`` loads with ``strict=True``; identical
  outputs in eval mode; identical outputs, gradients and BN running statistics after one train-mode step.
* ``check_losses``: our ``training.losses.train_loss`` + ``History`` vs. the original ``main.model_forward_train`` +
  ``main.rank_loss`` + ``crl_utils.History`` over a sequence of batches (including the NaN first batch).
* ``check_macs``: identical MACs.

The original code calls ``.cuda()`` (INF, History, model_forward_train), so these checks require CUDA.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from models import UDFNet, Bottleneck
from training.losses import History, train_loss
from utils import original_repo
from utils.parameter_count import DATASET_DIMS, count_macs


def _set_deterministic():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _max_abs_diff(a, b):
    a, b = a.detach().double(), b.detach().double()
    both_nan = torch.isnan(a) & torch.isnan(b)
    d = (a - b).abs()
    d[both_nan] = 0
    return float(d.max()) if d.numel() else 0.0


def build_pair(name, seed=0, device="cuda"):
    """(original Netqmf, our UDFNet) with identical weights (original's random init copied into ours)."""
    CN = original_repo.original_classifiernet()
    L, R, K = DATASET_DIMS[name]
    torch.manual_seed(seed)
    orig = CN.Netqmf(hsi_channels=L, sar_channels=R, hidden_size=128, block=CN.Bottleneck, num_parallel=2,
                     num_reslayer=2, num_classes=K, bn_threshold=2e-2).to(device)
    ours = UDFNet(hsi_channels=L, sar_channels=R, hidden_size=128, block=Bottleneck, num_parallel=2,
                  num_reslayer=2, num_classes=K, bn_threshold=2e-2).to(device)
    ours.load_state_dict(orig.state_dict(), strict=True)
    return orig, ours


def check_model(name, batch=16, patch=11, seed=0, device="cuda"):
    _set_deterministic()
    orig, ours = build_pair(name, seed, device)
    L, R, K = DATASET_DIMS[name]
    report = {"dataset": name}
    report["param_names_shapes_equal"] = (
        [(n, tuple(p.shape)) for n, p in orig.named_parameters()] ==
        [(n, tuple(p.shape)) for n, p in ours.named_parameters()])
    report["buffer_names_shapes_equal"] = (
        [(n, tuple(b.shape)) for n, b in orig.named_buffers()] ==
        [(n, tuple(b.shape)) for n, b in ours.named_buffers()])

    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    x = torch.randn(batch, L, patch, patch, generator=g).to(device)
    y = torch.randn(batch, R, patch, patch, generator=g).to(device)

    # eval mode
    orig.eval(); ours.eval()
    with torch.no_grad():
        o1, o2 = orig(x, y), ours(x, y)
    report["eval_max_abs_diff"] = max(_max_abs_diff(a, b) for a, b in zip(o1, o2))

    # train mode: forward + backward of a loss touching every output
    orig.train(); ours.train()
    tgt = torch.randint(0, K, (batch,), generator=g).to(device)
    outs = []
    for m in (orig, ours):
        m.zero_grad(set_to_none=True)
        out = m(x, y)
        loss = sum(nn.CrossEntropyLoss()(o, tgt) for o in out[:3]) + out[3].sum() + out[4].sum()
        loss.backward()
        outs.append(out)
    report["train_out_max_abs_diff"] = max(_max_abs_diff(a, b) for a, b in zip(*outs))
    gd = 0.0
    for (n1, p1), (n2, p2) in zip(orig.named_parameters(), ours.named_parameters()):
        if p1.grad is None or p2.grad is None:
            if (p1.grad is None) != (p2.grad is None):
                gd = float("inf")
            continue
        gd = max(gd, _max_abs_diff(p1.grad, p2.grad))
    report["grad_max_abs_diff"] = gd
    report["alpha_grad_is_none"] = ours.alpha.grad is None
    report["running_stats_max_abs_diff"] = max(_max_abs_diff(b1, b2.to(b1.dtype)) for b1, b2 in
                                               zip(orig.buffers(), ours.buffers()))
    return report


class _Args:
    def __init__(self, lamb):
        self.lamb = lamb


def check_losses(name, n_data=48, batch=8, n_batches=8, seed=0, device="cuda"):
    """Replays ``n_batches`` training batches through both loss implementations (no optimizer step)."""
    _set_deterministic()
    crl = original_repo.original_crl_utils()
    ns = {"torch": torch, "nn": nn, "np": np}
    fns = original_repo.extract_functions("main.py", ["rank_loss", "model_forward_train"], ns)
    orig, ours = build_pair(name, seed, device)
    orig.train(); ours.train()
    L, R, K = DATASET_DIMS[name]
    g = torch.Generator(device="cpu").manual_seed(seed + 2)
    X = torch.randn(n_data, L, 11, 11, generator=g)
    Y = torch.randn(n_data, R, 11, 11, generator=g)
    T = torch.randint(1, K + 1, (n_data,), generator=g)          # 1-based labels as stored by the original
    h_o, s_o = crl.History(n_data), crl.History(n_data)
    h_n, s_n = History(n_data), History(n_data)
    rows = []
    order = torch.randperm(n_data, generator=g)
    for b in range(n_batches):
        idx = order[(b * batch) % n_data:(b * batch) % n_data + batch]
        bt = {"HSI": X[idx], "SAR": Y[idx], "labels": T[idx], "indexes": idx}
        orig.zero_grad(set_to_none=True); ours.zero_grad(set_to_none=True)
        loss_o, *_ = fns["model_forward_train"](0, orig, _Args(1.0), bt, h_o, s_o)
        loss_o.backward()
        out = ours(bt["HSI"].to(device), bt["SAR"].to(device))
        loss_n, parts = train_loss(ours, out, (bt["labels"] - 1).to(device), idx, h_n, s_n, rank_loss_weight=1.0)
        loss_n.backward()
        gd = max(_max_abs_diff(p1.grad, p2.grad) for p1, p2 in zip(orig.parameters(), ours.parameters())
                 if p1.grad is not None)
        grads_finite = all(torch.isfinite(p.grad).all() for p in ours.parameters() if p.grad is not None)
        rows.append({
            "batch": b, "loss_orig": float(loss_o.detach()), "loss_ours": float(loss_n.detach()),
            "loss_diff": _max_abs_diff(loss_o, loss_n), "grad_max_abs_diff": gd, "grads_finite": bool(grads_finite),
            "history_diff": float(np.nanmax(np.abs(h_o.correctness - h_n.correctness)) +
                                  np.nanmax(np.abs(s_o.correctness - s_n.correctness))),
        })
    return rows


def check_macs(name, device="cuda"):
    orig, ours = build_pair(name, 0, device)
    L, R, _ = DATASET_DIMS[name]
    return count_macs(orig, L, R, 11, device), count_macs(ours, L, R, 11, device)
