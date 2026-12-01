"""Optimizer and LR scheduler exactly as released (``main.get_optimizer`` / ``main.get_scheduler``).

* ``Adam(model.parameters(), lr, weight_decay)`` -- Adam's coupled L2 weight decay on every parameter (BN and
  CCA ``gamma`` included), as released (weight decay hard-coded to 1e-5 there; 1e-5 in the configs).
* ``ReduceLROnPlateau(optimizer, "max", patience=50, factor=0.3)`` with torch defaults (threshold 1e-4 'rel',
  cooldown 0). The released ``verbose=True`` argument no longer exists in torch 2.14 (it only printed) and is omitted.
  With early-stopping patience 20 on the same metric this scheduler can never reduce the LR (audit H.6); it is
  preserved exactly and its (expected zero) LR reductions are recorded per run.
"""
import torch.optim as optim


def build_optimizer(model, tcfg):
    if tcfg.get("optimizer", "adam") != "adam":
        raise ValueError("the released code uses Adam")
    return optim.Adam(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))


def build_scheduler(optimizer, tcfg):
    """Released ReduceLROnPlateau (default, Group A), or ``None`` for ``type: none`` (Group B: constant LR,
    docs/PHASE4C_EXECUTION_PLAN.md Sec. 13.3). Any other type is rejected."""
    s = tcfg["lr_scheduler"]
    kind = s.get("type", "reduce_on_plateau")
    if kind == "none":
        return None
    if kind != "reduce_on_plateau":
        raise ValueError("the released code uses ReduceLROnPlateau (or 'none' for the Group B analysis)")
    return optim.lr_scheduler.ReduceLROnPlateau(optimizer, s["mode"], patience=int(s["patience"]),
                                                factor=float(s["factor"]))
