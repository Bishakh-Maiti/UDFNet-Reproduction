"""Training loop: port of ``UDFNet-Original/main.py`` ``train()`` (lines 212-298), ``model_forward_train``,
``model_forward_eval`` and ``model_eval``. Spec: docs/PHASE4A_TRAINING_AUDIT.md Sec. 1 and 3.

Verified bit-for-bit against a transcription of the released loop built from the ORIGINAL functions
(tests/test_trainer_equivalence.py): initial weights, per-batch losses, validation metrics, final weights and
gradients, optimizer/scheduler state, History, counters, checkpoints and global RNG consumption.

Released order (preserved exactly, because it fixes which random numbers initialise the weights and shuffle batches):
  set_seed -> DataLoader(train, shuffle=True) / DataLoader(val) -> model built on CPU -> Adam -> scheduler
  -> model to device -> History x2 -> epochs. During training, the only consumer of the global RNG is the
  RandomSampler, which draws one seed from the global CPU torch generator at the start of each epoch.

Per epoch (released): model.train(); optimizer.zero_grad() (discards leftover partial accumulation); for each
batch: loss / grad_accum_steps, backward, global_step += 1, step + zero_grad every grad_accum_steps on the GLOBAL
counter; validation; scheduler.step(fused val acc); strict-> improvement; checkpoint.pt every epoch, copied to
model_best.pt on improvement; stop when n_no_improve >= patience.

The trainer receives ONLY the training and validation datasets; it never sees the test set.
Non-finite batch losses (the released first-batch ranking loss is NaN) are counted and logged, never acted on.
"""
import csv
import math
import os
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader

from training.losses import History, train_loss, eval_loss
from training.optimizer import build_optimizer, build_scheduler
from utils.checkpoint import save_checkpoint
from utils.seed import set_seed

EPOCH_LOG_FIELDS = ["epoch", "train_loss_scaled_mean", "n_batches", "n_nonfinite_batch_losses", "global_step",
                    "val_loss", "val_hsi_acc", "val_sar_acc", "val_fused_acc", "lr", "is_improvement",
                    "n_no_improve", "best_metric", "scheduler_num_bad_epochs"]


@dataclass
class EarlyStopState:
    best_metric: float = -np.inf
    n_no_improve: int = 0


def epoch_end_update(state, scheduler, tuning_metric, patience):
    """Released epoch-end logic (main.py lines 275-296): scheduler first, then strict-> improvement test.
    Returns (is_improvement, stop).

    Group B options (docs/PHASE4C_EXECUTION_PLAN.md Sec. 13): ``scheduler=None`` -> no scheduler step (constant LR);
    ``patience=None`` -> early stopping disabled (``stop`` is always False). The improvement counters are still
    computed so that the logged history is identical to Group A's for the epochs both runs share."""
    if scheduler is not None:
        scheduler.step(tuning_metric)
    is_improvement = tuning_metric > state.best_metric
    if is_improvement:
        state.best_metric = tuning_metric
        state.n_no_improve = 0
    else:
        state.n_no_improve += 1
    return is_improvement, (patience is not None and state.n_no_improve >= patience)


def validate(model, loader, device):
    """Port of ``model_eval`` + ``model_forward_eval``: eval mode, no_grad, argmax of each head, accuracy_score;
    loss = mean over batches of the 3-CE sum (unweighted by batch size, as released)."""
    model.eval()
    with torch.no_grad():
        losses, hsi_preds, sar_preds, hsi_sar_preds, tgts = [], [], [], [], []
        for batch in loader:
            hsi, sar, tgt = batch["HSI"], batch["SAR"], batch["labels"]
            hsi, sar, tgt = hsi.to(device), sar.to(device), tgt.to(device)
            tgt = tgt - 1
            outputs = model(hsi, sar)
            loss = eval_loss(outputs, tgt)
            losses.append(loss.item())
            hsi_sar_logits, hsi_logits, sar_logits = outputs[0], outputs[1], outputs[2]
            hsi_preds.append(hsi_logits.argmax(dim=1).cpu().detach().numpy())
            sar_preds.append(sar_logits.argmax(dim=1).cpu().detach().numpy())
            hsi_sar_preds.append(hsi_sar_logits.argmax(dim=1).cpu().detach().numpy())
            tgts.append(tgt.cpu().detach().numpy())
    metrics = {"loss": np.mean(losses)}
    tgts = [l for sl in tgts for l in sl]
    hsi_preds = [l for sl in hsi_preds for l in sl]
    sar_preds = [l for sl in sar_preds for l in sl]
    hsi_sar_preds = [l for sl in hsi_sar_preds for l in sl]
    metrics["hsi_acc"] = accuracy_score(tgts, hsi_preds)
    metrics["sar_acc"] = accuracy_score(tgts, sar_preds)
    metrics["hsi_sar_acc"] = accuracy_score(tgts, hsi_sar_preds)
    return metrics


@dataclass
class TrainOutput:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: object
    result: dict = field(default_factory=dict)
    record: dict = field(default_factory=dict)


CHECKPOINT_SELECTIONS = ("best_val", "final_epoch")


def train_loop(model, optimizer, scheduler, train_loader, val_loader, tcfg, device, run_dir, record=False):
    """Released loop (Group A defaults). Group B options, all off by default:
    ``early_stop_patience: null`` (no early stopping), ``scheduler=None`` (constant LR, from
    ``lr_scheduler.type: none``) and ``checkpoint_selection: final_epoch`` (``model_best.pt`` is not written;
    the final epoch's ``checkpoint.pt`` is the evaluated model). With the defaults the code path, outputs and the
    keys of the returned result are exactly the released/Group A ones."""
    accum = int(tcfg["grad_accum_steps"])
    patience = tcfg["early_stop_patience"]
    patience = None if patience is None else int(patience)
    selection = tcfg.get("checkpoint_selection", "best_val")
    if selection not in CHECKPOINT_SELECTIONS:
        raise ValueError(f"checkpoint_selection must be one of {CHECKPOINT_SELECTIONS}, got {selection!r}")
    max_epochs = int(tcfg["max_epochs"])
    rank_w = float(tcfg["rank_loss_weight"])
    l1 = tcfg.get("l1_sparsity", {}) or {}
    l1_on, l1_w = bool(l1.get("enabled", False)), float(l1.get("weight", 0.05))

    global_step = 0
    es = EarlyStopState()
    hsi_history = History(len(train_loader.dataset))
    sar_history = History(len(train_loader.dataset))
    rec = {"batch_losses": [], "val": []}
    log_rows, best_epoch, stop_reason = [], None, "max_epochs"
    lr0 = optimizer.param_groups[0]["lr"]
    lr_changes, last_lr = 0, lr0

    for i_epoch in range(0, max_epochs):
        train_losses = []
        model.train()
        optimizer.zero_grad()
        for batch in train_loader:
            hsi, sar, tgt = batch["HSI"], batch["SAR"], batch["labels"]
            tgt = tgt - 1
            idx = batch["indexes"]
            hsi, sar, tgt = hsi.to(device), sar.to(device), tgt.to(device)
            outputs = model(hsi, sar)
            loss, _ = train_loss(model, outputs, tgt, idx, hsi_history, sar_history, rank_loss_weight=rank_w,
                                 l1_enabled=l1_on, l1_weight=l1_w)
            if accum > 1:
                loss = loss / accum
            train_losses.append(loss.item())
            loss.backward()
            global_step += 1
            if global_step % accum == 0:
                optimizer.step()
                optimizer.zero_grad()
        if record:
            rec["batch_losses"].append(list(train_losses))

        metrics = validate(model, val_loader, device)
        if record:
            rec["val"].append(dict(metrics))
        tuning_metric = metrics["hsi_sar_acc"]
        is_improvement, stop = epoch_end_update(es, scheduler, tuning_metric, patience)
        if is_improvement:
            best_epoch = i_epoch + 1
        save_checkpoint({"epoch": i_epoch + 1, "state_dict": model.state_dict(),
                         "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict() if scheduler is not None else None,
                         "n_no_improve": es.n_no_improve, "best_metric": float(es.best_metric)},
                        is_improvement if selection == "best_val" else False, run_dir)
        lr_now = optimizer.param_groups[0]["lr"]
        if lr_now != last_lr:
            lr_changes += 1
            last_lr = lr_now
        row = {"epoch": i_epoch + 1,
               "train_loss_scaled_mean": float(np.mean(train_losses)),
               "n_batches": len(train_losses),
               "n_nonfinite_batch_losses": int(sum(not math.isfinite(x) for x in train_losses)),
               "global_step": global_step, "val_loss": float(metrics["loss"]),
               "val_hsi_acc": float(metrics["hsi_acc"]), "val_sar_acc": float(metrics["sar_acc"]),
               "val_fused_acc": float(metrics["hsi_sar_acc"]), "lr": lr_now, "is_improvement": bool(is_improvement),
               "n_no_improve": es.n_no_improve, "best_metric": float(es.best_metric),
               "scheduler_num_bad_epochs": int(scheduler.num_bad_epochs) if scheduler is not None else ""}
        log_rows.append(row)
        _append_csv(os.path.join(run_dir, "train_log.csv"), row)
        if stop:
            stop_reason = "early_stop"
            break

    rec.update(global_step=global_step, n_no_improve=es.n_no_improve, best_metric=es.best_metric,
               hsi_history=hsi_history, sar_history=sar_history)
    result = {"epochs_run": len(log_rows), "best_epoch": best_epoch, "best_val_fused_acc": float(es.best_metric),
              "stop_reason": stop_reason, "lr_reductions": lr_changes, "initial_lr": lr0, "final_lr": last_lr,
              "global_step": global_step,
              "n_nonfinite_batch_losses_total": int(sum(r["n_nonfinite_batch_losses"] for r in log_rows)),
              "epoch_log": log_rows}
    if selection != "best_val" or scheduler is None or patience is None:      # Group B only: Group A keys unchanged
        result["group_b_options"] = {"checkpoint_selection": selection,
                                     "lr_scheduler": "none" if scheduler is None else "reduce_on_plateau",
                                     "early_stopping": "disabled" if patience is None else patience,
                                     "evaluated_epoch": len(log_rows) if selection == "final_epoch" else best_epoch}
    return result, rec


def _append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EPOCH_LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def train_from_scratch(seed, train_dataset, val_dataset, model_factory, tcfg, device, run_dir, record=False):
    """Released order: set_seed -> loaders -> model (CPU) -> Adam -> scheduler -> model.to(device) -> train."""
    set_seed(seed)
    bs, nw = int(tcfg["batch_size"]), int(tcfg.get("num_workers", 0))
    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=nw)
    val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=nw)
    model = model_factory()
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()} if record else None
    optimizer = build_optimizer(model, tcfg)
    scheduler = build_scheduler(optimizer, tcfg)
    model.to(device)
    os.makedirs(run_dir, exist_ok=True)
    result, rec = train_loop(model, optimizer, scheduler, train_loader, val_loader, tcfg, device, run_dir, record)
    if record:
        rec["initial_state"] = initial
    return TrainOutput(model, optimizer, scheduler, result, rec)
