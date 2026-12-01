"""Group B (secondary analysis; docs/PHASE4C_EXECUTION_PLAN.md Sec. 13) and Group A protection.

Group A must be unchanged: frozen config hashes, released defaults, released code path (the Phase 4B bit-for-bit
reference-loop tests in test_trainer_equivalence.py run the default path). Group B must train exactly 500 epochs at a
constant LR of 1e-4 with no scheduler and no early stopping, evaluate the final-epoch weights, never write or use
model_best.pt, and keep its outputs in a separate tree.
"""
import csv
import json
import os
import sys

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from models import UDFNet
from tests.conftest import requires_cuda
from tests.test_training import DictSet, toy_bundle, toy_cfg
from training import experiment as EXP
from training.optimizer import build_scheduler
from training.trainer import train_from_scratch
from utils.config import load_config, REPO_ROOT

SCRIPTS = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import aggregate_runs as AGG  # noqa: E402
import preflight as PF  # noqa: E402
import run_campaign as RC  # noqa: E402
import validate_results as VR  # noqa: E402

FROZEN_GROUP_A = {   # frozen by the Phase 4C pre-flight; the completed Group A runs carry these hashes
    "configs/trento.yaml": "39c27a76bd4da2b8aae43af3635d5d76165f5e83c8d32b3b486ef0af8acf23e0",
    "configs/augsburg.yaml": "1da1feb0f06f88f775f5a21190c1fb991926c1bdb1ea4431dc0c0b5924290a7e",
    "configs/berlin.yaml": "fc9f7d1a9e8f6d71d2aa76df0f7b41706055a7de499645e845115e5324ed8f35",
    "configs/trento_repo_protocol.yaml": "21b8266f5bf49a4fb7eba9453660342a6ca995b0726aaaaea1b3072e2e8931fa",
}
B_CONFIG = "configs/secondary/trento_500ep.yaml"
TCFG_A = {"batch_size": 64, "lr": 1e-4, "weight_decay": 1e-5, "max_epochs": 500, "grad_accum_steps": 3,
          "lr_scheduler": {"type": "reduce_on_plateau", "mode": "max", "patience": 50, "factor": 0.3},
          "early_stop_patience": 20, "rank_loss_weight": 1.0, "l1_sparsity": {"enabled": False, "weight": 0.05},
          "num_workers": 0}
TCFG_B = dict(TCFG_A, early_stop_patience=None, checkpoint_selection="final_epoch",
              lr_scheduler={"type": "none", "mode": "max", "patience": 50, "factor": 0.3})


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        out.update(flat(v, p + k + ".") if isinstance(v, dict) else {p + k: v})
    return out


# ------------------------------------------------------------------ Group A protection
@pytest.mark.parametrize("path", list(FROZEN_GROUP_A))
def test_group_a_config_hashes_unchanged(path):
    assert EXP.config_hash(load_config(os.path.join(REPO_ROOT, path))) == FROZEN_GROUP_A[path]


def test_group_a_defaults_are_the_released_ones():
    cfg = load_config(os.path.join(REPO_ROOT, "configs/trento.yaml"))
    t = cfg["train"]
    assert "checkpoint_selection" not in t and t["early_stop_patience"] == 20
    opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1e-4)
    s = build_scheduler(opt, t)
    assert isinstance(s, ReduceLROnPlateau) and s.patience == 50 and s.factor == 0.3 and s.mode == "max"
    assert build_scheduler(opt, TCFG_B) is None
    with pytest.raises(ValueError):
        build_scheduler(opt, dict(TCFG_A, lr_scheduler={"type": "cosine"}))


def test_group_b_config_differs_from_group_a_in_exactly_four_keys():
    a = flat(load_config(os.path.join(REPO_ROOT, "configs/trento.yaml")))
    b = flat(load_config(os.path.join(REPO_ROOT, B_CONFIG)))
    diff = {k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>")}
    assert diff == {"experiment.output_root", "train.early_stop_patience", "train.lr_scheduler.type",
                    "train.checkpoint_selection"}
    assert b["train.early_stop_patience"] is None and b["train.lr_scheduler.type"] == "none"
    assert b["train.checkpoint_selection"] == "final_epoch" and b["train.max_epochs"] == 500
    assert b["train.lr"] == 1e-4 and b["experiment.protocol"] == "fixed_split"


# ------------------------------------------------------------------ Group B training behaviour (synthetic)
@requires_cuda
def test_group_b_trains_exactly_500_epochs_at_constant_lr_without_early_stopping(tmp_path):
    L, R, K = 6, 2, 3
    out = train_from_scratch(430, DictSet(64, L, R, K, 1), DictSet(16, L, R, K, 2),
                             lambda: UDFNet(L, R, num_classes=K), TCFG_B, "cuda", str(tmp_path))
    res, log = out.result, out.result["epoch_log"]
    assert res["epochs_run"] == 500 and len(log) == 500 and res["stop_reason"] == "max_epochs"
    assert all(r["lr"] == 1e-4 for r in log) and res["lr_reductions"] == 0
    assert res["initial_lr"] == res["final_lr"] == 1e-4 and out.scheduler is None
    assert out.optimizer.param_groups[0]["lr"] == 1e-4
    # the released early-stopping rule WOULD have stopped this run: >= 20 consecutive non-improving epochs occurred
    assert max(r["n_no_improve"] for r in log) >= 20
    assert res["n_nonfinite_batch_losses_total"] == 1                 # only the released first-batch NaN
    assert all(r["scheduler_num_bad_epochs"] == "" for r in log)
    assert res["group_b_options"] == {"checkpoint_selection": "final_epoch", "lr_scheduler": "none",
                                      "early_stopping": "disabled", "evaluated_epoch": 500}
    assert not os.path.exists(tmp_path / "model_best.pt")             # best-validation selection never used
    ck = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ck["epoch"] == 500 and ck["scheduler"] is None
    sd = out.model.state_dict()
    assert all(torch.equal(ck["state_dict"][k].cpu(), sd[k].cpu()) for k in sd)   # checkpoint = final weights


@requires_cuda
def test_group_b_epochs_shared_with_group_a_are_identical(tmp_path):
    """Plan Sec. 13.4: Group B's first E_A epochs reproduce Group A's log and weights exactly."""
    L, R, K = 6, 2, 3
    tr, va = DictSet(128, L, R, K, 3), DictSet(32, L, R, K, 4)
    mk = lambda: UDFNet(L, R, num_classes=K)  # noqa: E731
    a = train_from_scratch(431, tr, va, mk, dict(TCFG_A, max_epochs=60), "cuda", str(tmp_path / "a"))
    e_a = a.result["epochs_run"]
    b = train_from_scratch(431, tr, va, mk, dict(TCFG_B, max_epochs=e_a + 5), "cuda", str(tmp_path / "b"))
    la, lb = (list(csv.DictReader(open(tmp_path / x / "train_log.csv"))) for x in ("a", "b"))
    ok, n = VR.ab_logs_consistent(la, lb)
    assert ok and n == e_a and len(lb) == e_a + 5
    b2 = train_from_scratch(431, tr, va, mk, dict(TCFG_B, max_epochs=e_a), "cuda", str(tmp_path / "b2"))
    ca = torch.load(tmp_path / "a" / "checkpoint.pt", map_location="cpu", weights_only=True)["state_dict"]
    assert all(torch.equal(ca[k], v.cpu()) for k, v in b2.model.state_dict().items())
    assert os.path.exists(tmp_path / "a" / "model_best.pt") and "group_b_options" not in a.result   # Group A intact


def toy_cfg_b(root, max_epochs=25):
    c = toy_cfg(root, max_epochs=max_epochs)
    c["experiment"]["output_root"] = os.path.join(str(root), "secondary_500ep")
    c["train"].update(early_stop_patience=None, checkpoint_selection="final_epoch",
                      lr_scheduler={"type": "none", "mode": "max", "patience": 50, "factor": 0.3})
    return c


@requires_cuda
def test_group_b_evaluates_final_epoch_weights_in_a_separate_tree(tmp_path):
    from training.evaluation import predict
    from utils.checkpoint import load_checkpoint
    b = toy_bundle()
    m = EXP.run_experiment(toy_cfg_b(tmp_path), b, 430, log=lambda *a: None)
    d = EXP.run_dir(toy_cfg_b(tmp_path), 430)
    assert "secondary_500ep" in d and os.path.isdir(d)
    assert not os.path.exists(os.path.join(d, "model_best.pt"))
    assert m["training"]["epochs_run"] == 25 and m["training"]["group_b_options"]["evaluated_epoch"] == 25
    fresh = UDFNet(6, 2, num_classes=3).cuda()
    ck = load_checkpoint(fresh, os.path.join(d, "checkpoint.pt"), map_location="cuda")
    assert ck["epoch"] == 25
    saved = np.load(os.path.join(d, "predictions_test.npz"))
    assert np.array_equal(predict(fresh, b.test, 200, "cuda")["y_pred"], saved["y_pred"])
    # the Group A tree under the same root is untouched by Group B
    assert not os.path.exists(os.path.join(str(tmp_path), "toy"))


@requires_cuda
def test_group_b_restart_skip_and_never_overwrite(tmp_path):
    b, cfg = toy_bundle(), toy_cfg_b(tmp_path, max_epochs=3)
    d = EXP.run_dir(cfg, 430)
    os.makedirs(d + ".partial")
    EXP.run_experiment(cfg, b, 430, log=lambda *a: None)
    assert os.path.isdir(d + ".partial.failed-1") and os.path.isfile(os.path.join(d, "metrics.json"))
    logs = []
    EXP.run_experiment(cfg, b, 430, log=logs.append)
    assert logs[0].startswith("[skip]")


# ------------------------------------------------------------------ campaign tools for Group B
def write_fake_b_run(root, seed, epochs=500, lr_final=1e-4, options=None, with_best=False):
    """Synthetic completed Group B run (consistent predictions/metrics) for tool tests."""
    from tests.test_campaign_tools import fake_run
    cfg, d, m = fake_run(root, "trento_500ep", seed)
    os.remove(os.path.join(d, "model_best.pt"))
    if with_best:
        open(os.path.join(d, "model_best.pt"), "w").close()
    m["training"].update(epochs_run=epochs, stop_reason="max_epochs", initial_lr=1e-4, final_lr=lr_final,
                         group_b_options=options or {"checkpoint_selection": "final_epoch", "lr_scheduler": "none",
                                                     "early_stopping": "disabled", "evaluated_epoch": epochs})
    json.dump(m, open(os.path.join(d, "metrics.json"), "w"))
    with open(os.path.join(d, "train_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss_scaled_mean", "val_loss", "val_hsi_acc", "val_sar_acc",
                                          "val_fused_acc", "lr"])
        w.writeheader()
        for e in range(1, epochs + 1):
            w.writerow({"epoch": e, "train_loss_scaled_mean": 1 / e, "val_loss": 0.1, "val_hsi_acc": 0.99,
                        "val_sar_acc": 0.9, "val_fused_acc": 1.0, "lr": 1e-4})
    return cfg, d, m


def test_group_b_runs_go_to_their_own_tree():
    a, b = RC.load_group_config("trento_clean"), RC.load_group_config("trento_500ep")
    da, db = RC.group_run_dir(a, 430, "ROOT"), RC.group_run_dir(b, 430, "ROOT")
    assert os.path.normpath(da) == os.path.normpath("ROOT/trento/fixed_split/seed_430")
    assert os.path.normpath(db) == os.path.normpath("ROOT/secondary_500ep/trento/fixed_split/seed_430")
    assert VR.run_tree(RC.rel(os.path.join(RC.ROOT, db))) == "secondary"
    assert VR.run_tree("experiments/trento/fixed_split/seed_430") == "clean"
    assert VR.run_tree("experiments/trento/released_code_intended/seed_430") == "diagnostic"


def test_check_run_accepts_valid_group_b_run(tmp_path):
    cfg, d, _ = write_fake_b_run(tmp_path, 430)
    assert RC.check_run(d, cfg, EXP.config_hash(cfg), 430, "secondary") == []


@pytest.mark.parametrize("bad", ["epochs", "lr", "options", "best"])
def test_check_run_detects_group_b_violations(tmp_path, bad):
    kw = {"epochs": {"epochs": 499}, "lr": {"lr_final": 3e-5},
          "options": {"options": {"checkpoint_selection": "best_val"}}, "best": {"with_best": True}}[bad]
    cfg, d, _ = write_fake_b_run(tmp_path, 430, **kw)
    assert RC.check_run(d, cfg, EXP.config_hash(cfg), 430, "secondary"), bad


def test_group_a_run_with_group_b_options_is_rejected(tmp_path):
    from tests.test_campaign_tools import fake_run
    cfg, d, m = fake_run(tmp_path, "trento_clean", 430)
    m["training"]["group_b_options"] = {"checkpoint_selection": "final_epoch"}
    json.dump(m, open(os.path.join(d, "metrics.json"), "w"))
    assert RC.check_run(d, cfg, EXP.config_hash(cfg), 430, "clean")


def test_group_b_summary_is_separate_and_reports_final_epoch(tmp_path):
    for s in RC.SEEDS:
        write_fake_b_run(tmp_path, s)
    cfg = RC.load_group_config("trento_500ep")
    S = AGG.summarise("trento_500ep", str(tmp_path), EXP.config_hash(cfg))
    assert S["complete"] and not S["headline"] and S["kind"] == "secondary"
    assert all(VR.run_tree(r) == "secondary" for r in S["run_dirs"])
    assert S["training"]["all_runs_completed_exactly_max_epochs"] and S["training"]["max_epochs"] == 500
    assert S["final_epoch_log"]["lr"]["mean"] == 1e-4 and S["final_epoch_log"]["val_fused_acc"]["n"] == 10
    p = AGG.summary_path(str(tmp_path / "results"), "trento_500ep")
    assert p.replace("\\", "/").endswith("results/secondary_500ep/trento_summary.json")
    assert AGG.summary_path("R", "trento_clean").replace("\\", "/") == "R/trento_summary.json"   # Group A unchanged


def test_preflight_conformance_for_group_b_and_frozen_hash_rule():
    cfg_b = RC.load_group_config("trento_500ep")
    assert all(PF.get(cfg_b, k) == v for k, v in PF.approved_for("secondary").items())
    cfg_a = RC.load_group_config("trento_clean")
    assert all(PF.get(cfg_a, k) == v for k, v in PF.approved_for("clean").items())
    assert any(PF.get(cfg_b, k) != v for k, v in PF.approved_for("clean").items())   # B is not an A config


def test_run_block_refuses_group_without_frozen_hash(tmp_path):
    manifest = {"config_hashes": {"trento_clean": "x"}, "timeline": []}
    RC.write_manifest(str(tmp_path), manifest)
    with pytest.raises(RC.Halt, match="not frozen"):
        RC.run_block("trento_500ep", [430], str(tmp_path), manifest, "cpu")
