"""Uncertainty-aware dynamic fusion (paper Sec. 3.3, Eqs. 2, 16, 17), as implemented in the released code.

Released code (verbatim semantics):
    energy_m = log(sum_k exp(logits_m[k]))          # = -u_m with tau_m = 1 (paper Eq. 17)
    conf_m   = energy_m / 10                         # lambda_m = alpha*u_m + beta with alpha = -0.1, beta = 0 (fixed)
    fused    = logits_hsi * conf_hsi.detach() + logits_rad * conf_rad.detach()

The paper's Eq. (16) describes *learnable* alpha_m < 0 and beta_m >= 0; the released code uses the fixed values above
(audit Sec. C, "Fusion weight"). The plain ``log(sum(exp(.)))`` formula is kept instead of ``torch.logsumexp`` for
numerical fidelity: the two agree to float32 precision for |logits| below ~88, above which the plain formula
overflows to inf. The trainer does not alter behaviour on non-finite values (the released ranking loss is
legitimately NaN on the very first batch, see training/losses.py); it records them in the run log instead.
The returned confidences are NOT detached -- they receive gradients from the ranking loss.
"""
import torch

ENERGY_SCALE = 10


def energy_score(logits):
    """log-sum-exp of the logits over classes, computed exactly as in the released code."""
    return torch.log(torch.sum(torch.exp(logits), dim=1))


def energy_confidence(logits):
    """Per-sample fusion confidence ``energy / 10`` with shape (B,)."""
    return energy_score(logits) / ENERGY_SCALE


def dynamic_fusion(hsi_logits, sar_logits):
    """Returns (fused_logits, hsi_conf0, sar_conf0) exactly as the released ``Netqmf.forward``."""
    hsi_conf0 = energy_confidence(hsi_logits)
    sar_conf0 = energy_confidence(sar_logits)
    hsi_conf = torch.reshape(hsi_conf0, (-1, 1))
    sar_conf = torch.reshape(sar_conf0, (-1, 1))
    hsi_sar_logits = (hsi_logits * hsi_conf.detach() + sar_logits * sar_conf.detach())
    return hsi_sar_logits, hsi_conf0, sar_conf0
