"""Training losses, ported from the released UDFNet code (main.py, utils/crl_utils.py).

Total loss per batch (released ``model_forward_train``; paper Eq. 21 with gamma = ``rank_loss_weight`` = 1):

    L = CE(hsi_logits, y) + CE(sar_logits, y) + CE(fused_logits, y)
        + rank_loss_weight * (rank_loss(conf_hsi) + rank_loss(conf_sar))
        [+ l1_weight * L1(bn2 scales)   -- AsyFFNet sparsity term, OFF by default]

Ranking regulariser (the paper's L_extra, Eqs. 18-20) is the released CRL/QMF-style implementation:
* ``History`` accumulates each training sample's per-epoch CE loss (named "correctness" in the original) and
  its latest confidence. ``max_correctness_update`` exists but is never called by the released loop.
* pairs are formed within the batch by ``torch.roll(., -1)``; targets/margins come from the min-max-normalised
  cumulative losses; ``MarginRankingLoss(margin=0)`` is applied as in the original.

Released-code behaviour preserved on purpose: on the very first batch of training every cumulative loss is 0, the
min-max normalisation is 0/0 = NaN, and the ranking loss (hence the logged total loss) is NaN. Gradients stay finite
because ``clamp_min``'s backward is 0 where its input is NaN, so training proceeds normally. This is verified against
the original in tests/test_equivalence_original.py.

Implementation-only change: the original calls ``.cuda()``; here tensors go to the device of the confidences.
"""
import numpy as np
import torch
import torch.nn as nn


class History(object):
    """Port of ``utils/crl_utils.History`` (device-agnostic)."""

    def __init__(self, n_data):
        self.correctness = np.zeros((n_data))
        self.confidence = np.zeros((n_data))
        self.max_correctness = 1

    # correctness update
    def correctness_update(self, data_idx, correctness, confidence):
        data_idx = data_idx.cpu().numpy()

        self.correctness[data_idx] += correctness.cpu().numpy()
        self.confidence[data_idx] = confidence.cpu().detach().numpy()

    # max correctness update (present in the original; never called by the released training loop)
    def max_correctness_update(self, epoch):
        if epoch > 1:
            self.max_correctness += 1

    # correctness normalize (0 ~ 1) range
    def correctness_normalize(self, data):
        data_min = self.correctness.min()
        data_max = float(self.correctness.max())

        return (data - data_min) / (data_max - data_min)

    # get target & margin
    def get_target_margin(self, data_idx1, data_idx2, device=None):
        data_idx1 = data_idx1.cpu().numpy()
        data_idx2 = data_idx2.cpu().numpy() if torch.is_tensor(data_idx2) else data_idx2
        cum_correctness1 = self.correctness[data_idx1]
        cum_correctness2 = self.correctness[data_idx2]
        # normalize correctness values (0/0 -> NaN on the first batch, as in the original)
        with np.errstate(invalid="ignore", divide="ignore"):
            cum_correctness1 = self.correctness_normalize(cum_correctness1)
            cum_correctness2 = self.correctness_normalize(cum_correctness2)
        # make target pair
        n_pair = len(data_idx1)
        target1 = cum_correctness1[:n_pair]
        target2 = cum_correctness2[:n_pair]
        # calc target
        greater = np.array(target1 > target2, dtype='float')
        less = np.array(target1 < target2, dtype='float') * (-1)

        target = greater + less
        target = torch.from_numpy(target).float().to(device)
        # calc margin
        margin = abs(target1 - target2)
        margin = torch.from_numpy(margin).float().to(device)

        return target, margin


def rank_loss(confidence, idx, history):
    """Port of ``main.rank_loss``."""
    # make input pair
    rank_input1 = confidence
    rank_input2 = torch.roll(confidence, -1)
    idx2 = torch.roll(idx, -1)

    # calc target, margin
    rank_target, rank_margin = history.get_target_margin(idx, idx2, device=confidence.device)
    rank_target_nonzero = rank_target.clone()
    rank_target_nonzero[rank_target_nonzero == 0] = 1
    rank_input2 = rank_input2 + rank_margin / rank_target_nonzero

    # ranking loss
    ranking_loss = nn.MarginRankingLoss(margin=0.0)(rank_input1,
                                                    rank_input2,
                                                    -rank_target)

    return ranking_loss


def classification_losses(hsi_sar_logits, hsi_logits, sar_logits, tgt):
    """The three mean-reduced CE terms (unimodal HSI, unimodal radar, fused)."""
    hsi_clf_loss = nn.CrossEntropyLoss()(hsi_logits, tgt)
    sar_clf_loss = nn.CrossEntropyLoss()(sar_logits, tgt)
    hsi_sar_clf_loss = nn.CrossEntropyLoss()(hsi_sar_logits, tgt)
    return hsi_clf_loss, sar_clf_loss, hsi_sar_clf_loss


def bn2_slim_params(model):
    """AsyFFNet's selection of BN scale slices for the L1 sparsity term (main_train.py, quoted):

        for name, param in model.named_parameters():
            if param.requires_grad and name.endswith('weight') and 'bn2' in name:
                if len(slim_params) % 2 == 0:
                    slim_params.append(param[:len(param) // 2])
                else:
                    slim_params.append(param[len(param) // 2:])

    Source: github.com/formango/HSI_SAR_Multisource_Classification_AsyFFNet (no license shown; quoted for
    attribution). Slices are rebuilt at every call (same values and gradients as building them once).
    """
    slim_params = []
    for name, param in model.named_parameters():
        if param.requires_grad and name.endswith('weight') and 'bn2' in name:
            if len(slim_params) % 2 == 0:
                slim_params.append(param[:len(param) // 2])
            else:
                slim_params.append(param[len(param) // 2:])
    return slim_params


def l1_sparsity(model):
    """AsyFFNet ``L1_norm = sum([L1_penalty(m) for m in slim_params])`` with ``L1_penalty = |.|.sum()``."""
    return sum([torch.abs(m).sum() for m in bn2_slim_params(model)])


def train_loss(model, outputs, tgt, idx, hsi_history, sar_history, rank_loss_weight=1.0,
               l1_enabled=False, l1_weight=0.05):
    """Port of ``main.model_forward_train`` after the forward pass (``tgt`` already 0-based).

    Returns (loss, parts) where ``parts`` holds detached scalars for logging. History updates happen here, after
    the ranking losses are computed, in the released order. Inferred placement of the optional L1 term: added to
    the total loss before gradient-accumulation scaling (AsyFFNet adds it to the loss before ``backward``).
    """
    hsi_sar_logits, hsi_logits, sar_logits, hsi_conf, sar_conf = outputs

    hsi_clf_loss, sar_clf_loss, hsi_sar_clf_loss = classification_losses(hsi_sar_logits, hsi_logits, sar_logits, tgt)
    clf_loss = hsi_clf_loss + sar_clf_loss + hsi_sar_clf_loss

    hsi_loss = nn.CrossEntropyLoss(reduction='none')(hsi_logits, tgt).detach()
    sar_loss = nn.CrossEntropyLoss(reduction='none')(sar_logits, tgt).detach()

    hsi_rank_loss = rank_loss(hsi_conf, idx, hsi_history)
    sar_rank_loss = rank_loss(sar_conf, idx, sar_history)

    hsi_history.correctness_update(idx, hsi_loss, hsi_conf.squeeze())
    sar_history.correctness_update(idx, sar_loss, sar_conf.squeeze())

    loss = clf_loss + rank_loss_weight * (hsi_rank_loss + sar_rank_loss)
    l1 = None
    if l1_enabled:
        l1 = l1_sparsity(model)
        loss = loss + l1_weight * l1

    parts = {
        "ce_hsi": hsi_clf_loss.item(), "ce_sar": sar_clf_loss.item(), "ce_fused": hsi_sar_clf_loss.item(),
        "rank_hsi": hsi_rank_loss.item(), "rank_sar": sar_rank_loss.item(),
        "l1": (l1.item() if l1 is not None else 0.0),
    }
    return loss, parts


def eval_loss(outputs, tgt):
    """Port of ``main.model_forward_eval``: sum of the three CE terms (no ranking term)."""
    hsi_sar_logits, hsi_logits, sar_logits, _, _ = outputs
    a, b, c = classification_losses(hsi_sar_logits, hsi_logits, sar_logits, tgt)
    return torch.mean(a + b + c)
