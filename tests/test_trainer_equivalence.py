"""Reference-loop equivalence (Phase 4A Sec. 8, items 1-2).

REFERENCE side = a verbatim transcription of UDFNet-Original/main.py ``train()`` lines 212-298, executed with the
ORIGINAL building blocks compiled read-only from the original repository:
``utils/utils.set_seed``, ``utils/utils.save_checkpoint``, ``main.get_optimizer``, ``main.model_forward_train``,
``main.model_forward_eval``, ``main.model_eval``, ``main.rank_loss``, ``main.CustomDataset``,
``utils/crl_utils.History`` and ``models/ClassifierNet.Netqmf``.
``main.train()`` itself cannot run (it is hard-wired to cached Trento tensors and CLI parsing at import).

Transcription differences (both unavoidable, neither affects numerics):
* ``ReduceLROnPlateau(..., verbose=True)``: ``verbose`` no longer exists in torch 2.14 (it only printed); dropped.
* the original ``tqdm`` progress bar and logger calls are omitted (no state, no RNG).

OURS = ``training.trainer.train_from_scratch`` with ``models.UDFNet`` and ``training.losses``.
Compared bitwise: initial weights, per-batch losses (NaN-aware), per-epoch validation metrics, final weights, final
gradients, optimizer and scheduler state, History arrays, best metric / counters / global step, checkpoint files, and
the global RNG states after training (random-number consumption).
"""
import os
import random
import shutil

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader

from tests.conftest import requires_cuda
from tests.data_fixtures import bundle_for, config_for, requires_data
from utils import original_repo

pytestmark = [requires_cuda, pytest.mark.skipif(not original_repo.available(), reason="original repository not found")]

TCFG = {"batch_size": 64, "lr": 1e-4, "weight_decay": 1e-5, "max_epochs": 3, "grad_accum_steps": 3,
        "lr_scheduler": {"type": "reduce_on_plateau", "mode": "max", "patience": 50, "factor": 0.3},
        "early_stop_patience": 20, "rank_loss_weight": 1.0, "l1_sparsity": {"enabled": False, "weight": 0.05},
        "num_workers": 0}


class Args:  # the attributes main.py's functions read from ``args``
    lr, lr_factor, lr_patience, patience, lamb, gradient_accumulation_steps = 1e-4, 0.3, 50, 20, 1.0, 3

    def __init__(self, max_epochs):
        self.max_epochs = max_epochs


@pytest.fixture(scope="module")
def O():
    ns = {"torch": torch, "nn": nn, "np": np, "optim": optim, "accuracy_score": accuracy_score, "os": os,
          "shutil": shutil, "random": random, "Dataset": torch.utils.data.Dataset}
    crl = original_repo.original_crl_utils()
    ns["History"] = crl.History
    o = original_repo.extract_definitions(
        "main.py", ["CustomDataset", "get_optimizer", "rank_loss", "model_forward_train", "model_forward_eval",
                    "model_eval"], ns)
    o.update(original_repo.extract_definitions("utils/utils.py", ["set_seed", "save_checkpoint"], ns))
    o["History"] = crl.History
    o["CN"] = original_repo.original_classifiernet()
    return o


def reference_train(O, seed, trainset, valset, dims, max_epochs, ckpt_dir):
    """Transcription of main.py train(), lines 212-298 (see module docstring)."""
    L, R, K = dims
    args = Args(max_epochs)
    rec = {"batch_losses": [], "val": []}
    O["set_seed"](seed)
    train_loader = DataLoader(trainset, batch_size=64, shuffle=True)
    val_loader = DataLoader(valset, batch_size=64, shuffle=False)
    model = O["CN"].Netqmf(hsi_channels=L, sar_channels=R, hidden_size=128, block=O["CN"].Bottleneck, num_parallel=2,
                           num_reslayer=2, num_classes=K, bn_threshold=2e-2)
    rec["initial_state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer = O["get_optimizer"](model, args)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "max", patience=args.lr_patience,
                                                     factor=args.lr_factor)          # verbose=True dropped
    model.cuda()
    start_epoch, global_step, n_no_improve, best_metric = 0, 0, 0, -np.inf
    hsi_history = O["History"](len(train_loader.dataset))
    sar_history = O["History"](len(train_loader.dataset))
    for i_epoch in range(start_epoch, args.max_epochs):
        train_losses = []
        model.train()
        optimizer.zero_grad()
        for batch in train_loader:
            loss, hsi_sar_logits, hsi_logits, sar_logits, tgt = O["model_forward_train"](
                i_epoch, model, args, batch, hsi_history, sar_history)
            if args.gradient_accumulation_steps > 1:
                loss = loss / args.gradient_accumulation_steps
            train_losses.append(loss.item())
            loss.backward()
            global_step += 1
            if global_step % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
        rec["batch_losses"].append(train_losses)
        model.eval()
        metrics = O["model_eval"](np.inf, val_loader, model, args, store_preds=True)
        rec["val"].append(metrics)
        tuning_metric = metrics["hsi_sar_acc"]
        scheduler.step(tuning_metric)
        is_improvement = tuning_metric > best_metric
        if is_improvement:
            best_metric = tuning_metric
            n_no_improve = 0
        else:
            n_no_improve += 1
        O["save_checkpoint"]({"epoch": i_epoch + 1, "state_dict": model.state_dict(),
                              "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                              "n_no_improve": n_no_improve, "best_metric": best_metric}, is_improvement, ckpt_dir)
        if n_no_improve >= args.patience:
            break
    rec.update(global_step=global_step, n_no_improve=n_no_improve, best_metric=best_metric,
               hsi_history=hsi_history, sar_history=sar_history)
    return model, optimizer, scheduler, rec


def rng_states():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state()}


def assert_same_rng(a, b):
    assert a["python"] == b["python"]
    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y for x, y in zip(a["numpy"], b["numpy"]))
    assert torch.equal(a["torch"], b["torch"]) and torch.equal(a["cuda"], b["cuda"])


def same_nan(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


def compare_runs(ref, ours, tmp_ref, tmp_ours):
    (m1, o1, s1, r1), (m2, o2, s2, r2) = ref, ours
    # initial weights (same seed -> same CPU init sequence)
    assert r1["initial_state"].keys() == r2["initial_state"].keys()
    assert all(torch.equal(r1["initial_state"][k], r2["initial_state"][k]) for k in r1["initial_state"])
    # per-batch losses (first batch NaN in both) and per-epoch validation metrics
    assert len(r1["batch_losses"]) == len(r2["batch_losses"])
    for e1, e2 in zip(r1["batch_losses"], r2["batch_losses"]):
        assert same_nan(e1, e2)
    assert np.isnan(r1["batch_losses"][0][0]) and np.isnan(r2["batch_losses"][0][0])
    for v1, v2 in zip(r1["val"], r2["val"]):
        assert v1["loss"] == v2["loss"] and v1["hsi_acc"] == v2["hsi_acc"]
        assert v1["sar_acc"] == v2["sar_acc"] and v1["hsi_sar_acc"] == v2["hsi_sar_acc"]
    # final weights and buffers, final (leftover-accumulation) gradients
    sd1, sd2 = m1.state_dict(), m2.state_dict()
    assert sd1.keys() == sd2.keys() and all(torch.equal(sd1[k], sd2[k]) for k in sd1)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2 and (p1.grad is None) == (p2.grad is None), n1
        if p1.grad is not None:
            assert torch.equal(p1.grad, p2.grad), n1
    # optimizer and scheduler state
    os1, os2 = o1.state_dict(), o2.state_dict()
    assert os1["param_groups"] == os2["param_groups"] and os1["state"].keys() == os2["state"].keys()
    for k in os1["state"]:
        for f in os1["state"][k]:
            assert torch.equal(torch.as_tensor(os1["state"][k][f]), torch.as_tensor(os2["state"][k][f])), (k, f)
    assert s1.state_dict() == s2.state_dict()
    # History, counters
    for h in ("hsi_history", "sar_history"):
        assert np.array_equal(r1[h].correctness, r2[h].correctness) and np.array_equal(r1[h].confidence, r2[h].confidence)
    assert (r1["global_step"], r1["n_no_improve"], r1["best_metric"]) == (r2["global_step"], r2["n_no_improve"], r2["best_metric"])
    # checkpoint files
    for f in ("checkpoint.pt", "model_best.pt"):
        c1 = torch.load(os.path.join(tmp_ref, f), weights_only=False)
        c2 = torch.load(os.path.join(tmp_ours, f), weights_only=False)
        assert c1["epoch"] == c2["epoch"] and c1["n_no_improve"] == c2["n_no_improve"]
        assert c1["best_metric"] == c2["best_metric"]
        assert all(torch.equal(c1["state_dict"][k], c2["state_dict"][k]) for k in c1["state_dict"])


def run_pair(O, seed, trainset, valset, dims, epochs, tmp_path):
    from models import UDFNet
    from training.trainer import train_from_scratch
    L, R, K = dims
    d_ref, d_ours = str(tmp_path / "ref"), str(tmp_path / "ours")
    os.makedirs(d_ref); os.makedirs(d_ours)
    ref = reference_train(O, seed, trainset, valset, dims, epochs, d_ref)
    rng_ref = rng_states()
    tcfg = dict(TCFG, max_epochs=epochs)
    ours = train_from_scratch(seed, trainset, valset, lambda: UDFNet(L, R, num_classes=K), tcfg, "cuda", d_ours,
                              record=True)
    rng_ours = rng_states()
    compare_runs(ref, (ours.model, ours.optimizer, ours.scheduler, ours.record), d_ref, d_ours)
    assert_same_rng(rng_ref, rng_ours)                       # identical random-number consumption
    return ref, ours


def test_set_seed_port_matches_original(O):
    from utils.seed import set_seed
    O["set_seed"](431); a = rng_states()
    torch.rand(3); np.random.rand(); random.random()         # disturb
    set_seed(431); b = rng_states()
    assert_same_rng(a, b)
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark


def test_reference_loop_equivalence_synthetic(O, tmp_path):
    """3 epochs, 200 training samples (4 batches/epoch: 64+64+64+8) so optimizer steps fall at global steps 3, 6, 9,
    12 -- crossing epoch boundaries, with leftover accumulation discarded at epoch start."""
    g = torch.Generator().manual_seed(7)
    L, R, K = 6, 2, 3
    def make(n):
        return O["CustomDataset"](torch.randn(n, L, 11, 11, generator=g), torch.randn(n, R, 11, 11, generator=g),
                                  torch.randint(1, K + 1, (n,), generator=g), torch.arange(n))
    trainset, valset = make(200), make(50)
    ref, ours = run_pair(O, 430, trainset, valset, (L, R, K), 3, tmp_path)
    assert ours.record["global_step"] == 12 and ours.result["epochs_run"] == 3


@requires_data("trento")
def test_reference_loop_equivalence_real_trento(O, tmp_path):
    """1 epoch on the real clean Trento bundle (1,965 training / 492 validation samples)."""
    b = bundle_for("trento")
    run_pair(O, 432, b.train, b.val, (63, 1, 6), 1, tmp_path)
