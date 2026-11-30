"""Training-integration tests (Phase 4A Sec. 8): scheduler/early stopping (audit H.6), accumulation semantics,
non-finite loss handling, RNG hygiene of the dataset bundles, test-set isolation, checkpoint round trip, prediction
re-computation and failure recovery."""
import json
import os
import random

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from datasets.augmentation import AugmentationStream
from datasets.base import SceneCubes, AugmentedPatchDataset, PixelPatchDataset
from datasets.dataset_registry import DatasetBundle
from models import UDFNet
from tests.conftest import requires_cuda
from tests.data_fixtures import bundle_for, config_for, requires_data
from training import experiment as EXP
from training.trainer import EarlyStopState, epoch_end_update, train_from_scratch
from utils.metrics import classification_metrics

TCFG = {"batch_size": 64, "lr": 1e-4, "weight_decay": 1e-5, "max_epochs": 3, "grad_accum_steps": 3,
        "lr_scheduler": {"type": "reduce_on_plateau", "mode": "max", "patience": 50, "factor": 0.3},
        "early_stop_patience": 20, "rank_loss_weight": 1.0, "l1_sparsity": {"enabled": False, "weight": 0.05},
        "num_workers": 0}


# ------------------------------------------------------------------ H.6: scheduler vs early stopping
def _drive(n_val, rng, p_improve, max_epochs=500):
    opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1e-4)
    sch = ReduceLROnPlateau(opt, "max", patience=50, factor=0.3)
    st = EarlyStopState()
    assert st.best_metric == -np.inf and st.n_no_improve == 0 and sch.num_bad_epochs == 0   # start together
    correct = n_val // 2
    for ep in range(max_epochs):
        correct = min(n_val, correct + int(rng.integers(1, 4))) if rng.random() < p_improve else \
            max(0, correct - int(rng.integers(0, 3)))
        _, stop = epoch_end_update(st, sch, correct / n_val, patience=20)
        assert sch.num_bad_epochs == st.n_no_improve                 # same metric, same counters (N < 10,000)
        assert opt.param_groups[0]["lr"] == 1e-4                     # scheduler never fires
        if stop:
            assert st.n_no_improve == 20
            return "early_stop", ep + 1
    return "max_epochs", max_epochs


@pytest.mark.parametrize("n_val", [459, 492, 1692])                 # Augsburg / Trento / Berlin validation sizes
def test_scheduler_never_fires_before_early_stopping(n_val):
    rng = np.random.default_rng(n_val)
    outcomes = [_drive(n_val, rng, rng.uniform(0.02, 0.6)) for _ in range(300)]
    assert any(o[0] == "early_stop" for o in outcomes)


def test_scheduler_inert_even_when_training_reaches_max_epochs():
    opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1e-4)
    sch = ReduceLROnPlateau(opt, "max", patience=50, factor=0.3)
    st, acc = EarlyStopState(), 0.5
    for ep in range(500):                                             # improves every 19 epochs -> never stops
        acc += 1e-3 if ep % 19 == 0 else 0.0
        _, stop = epoch_end_update(st, sch, acc, patience=20)
        assert not stop and opt.param_groups[0]["lr"] == 1e-4


# ------------------------------------------------------------------ synthetic helpers
class DictSet(torch.utils.data.Dataset):
    def __init__(self, n, L, R, K, seed):
        g = torch.Generator().manual_seed(seed)
        self.h, self.s = torch.randn(n, L, 11, 11, generator=g), torch.randn(n, R, 11, 11, generator=g)
        self.y = torch.randint(1, K + 1, (n,), generator=g)
        self.y[:K] = torch.arange(1, K + 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"HSI": self.h[i], "SAR": self.s[i], "labels": self.y[i], "indexes": torch.tensor(i)}


@requires_cuda
def test_accumulation_steps_and_nonfinite_first_batch(tmp_path):
    """200 samples -> 4 batches/epoch; 3 epochs -> 12 batches -> optimizer steps at global steps 3, 6, 9, 12."""
    L, R, K = 6, 2, 3
    calls = {"n": 0}
    orig_step = torch.optim.Adam.step

    def counting_step(self, *a, **k):
        calls["n"] += 1
        return orig_step(self, *a, **k)
    torch.optim.Adam.step = counting_step
    try:
        out = train_from_scratch(430, DictSet(200, L, R, K, 1), DictSet(50, L, R, K, 2),
                                 lambda: UDFNet(L, R, num_classes=K), TCFG, "cuda", str(tmp_path), record=True)
    finally:
        torch.optim.Adam.step = orig_step
    assert calls["n"] == 4 and out.result["global_step"] == 12
    log = out.result["epoch_log"]
    assert [r["n_batches"] for r in log] == [4, 4, 4]
    assert log[0]["n_nonfinite_batch_losses"] == 1 and np.isnan(out.record["batch_losses"][0][0])
    assert out.result["n_nonfinite_batch_losses_total"] == 1 and out.result["epochs_run"] == 3
    assert out.model.alpha.grad is None                               # dead parameter, as released


def test_batches_per_epoch_are_not_multiples_of_accumulation():
    """Real clean training sets: 1,965 / 1,824 / 6,768 samples -> 31 / 29 / 106 batches of 64."""
    assert [-(-n // 64) for n in (1965, 1824, 6768)] == [31, 29, 106]
    assert all(n % 3 for n in (31, 29, 106))                          # leftover accumulation exists every epoch


# ------------------------------------------------------------------ RNG hygiene of dataset bundles
def _rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())


def _same(a, b):
    return a[0] == b[0] and all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
                                for x, y in zip(a[1], b[1])) and torch.equal(a[2], b[2])


@requires_data("trento", "augsburg")
@pytest.mark.parametrize("cfg_name", ["trento", "augsburg", "trento_repo_protocol"])
def test_building_and_iterating_bundles_leaves_global_rng_untouched(cfg_name):
    from datasets import build_datasets
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    before = _rng()
    name = "trento" if cfg_name.startswith("trento") else cfg_name
    b = build_datasets(config_for(name, cfg_name if cfg_name != name else None), log=lambda *a: None)
    sets = [b.train, b.val] + ([b.test] if b.test is not None else list(b.extra.values()))
    for ds in sets:
        for j in np.linspace(0, len(ds) - 1, 50).astype(int):
            ds[int(j)]
    assert _same(before, _rng())


@requires_data("berlin")
def test_iterating_berlin_bundle_leaves_global_rng_untouched():
    b = bundle_for("berlin")
    random.seed(2); np.random.seed(2); torch.manual_seed(2)
    before = _rng()
    for ds in (b.train, b.val, b.test):
        for j in np.linspace(0, len(ds) - 1, 50).astype(int):
            ds[int(j)]
    assert _same(before, _rng())


# ------------------------------------------------------------------ synthetic bundle for experiment-level tests
def toy_bundle(K=3, L=6, R=2):
    g = np.random.default_rng(0)
    cubes = SceneCubes(g.random((40, 40, L)).astype(np.float32), g.random((40, 40, R)).astype(np.float32), 11)
    pix = np.array([(r, c) for r in range(30) for c in range(30)])
    lab = (np.arange(len(pix)) % K) + 1
    tr, va, te = pix[:150], pix[150:200], pix[200:500]
    mk = lambda c, y, s: AugmentedPatchDataset.all_variants(cubes, c, y, AugmentationStream(s, len(c), (11, 11, L), (11, 11, R)))  # noqa
    b = DatasetBundle("toy", "fixed_split", cubes, mk(tr, lab[:150], 430), mk(va, lab[150:200], [430, 1]),
                      PixelPatchDataset(cubes, te, lab[200:500]))
    b.info = {"preprocessing": {}, "test_mask_sha256": "toy", "sizes": {}}
    return b


def toy_cfg(root, max_epochs=2, K=3, L=6, R=2):
    return {"experiment": {"name": "toy", "protocol": "fixed_split", "output_root": str(root), "seeds": [430]},
            "dataset": {"name": "toy", "hsi_bands": L, "radar_bands": R, "num_classes": K,
                        "augmentation": {"copies": 3, "noise_std": 0.02, "aug_seed": 430}, "paths": {}},
            "model": {"hidden_size": 128, "num_parallel": 2, "num_reslayer": 2, "bn_threshold": 0.02},
            "train": dict(TCFG, max_epochs=max_epochs), "eval": {"batch_size": 200}}


class GuardedSet(torch.utils.data.Dataset):
    """Wraps the test set; any access while the trainer is running is recorded."""
    training = False

    def __init__(self, ds):
        self.ds, self.violations = ds, 0

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        if GuardedSet.training:
            self.violations += 1
        return self.ds[i]

    def source_pixels(self):
        return self.ds.source_pixels()

    @property
    def labels(self):
        return self.ds.labels


@requires_cuda
def test_test_set_never_touched_during_training(tmp_path, monkeypatch):
    b = toy_bundle()
    b.test = GuardedSet(b.test)
    real = EXP.train_from_scratch

    def wrapped(*a, **k):
        GuardedSet.training = True
        try:
            return real(*a, **k)
        finally:
            GuardedSet.training = False
    monkeypatch.setattr(EXP, "train_from_scratch", wrapped)
    m = EXP.run_experiment(toy_cfg(tmp_path), b, 430, log=lambda *a: None)
    assert b.test.violations == 0 and m["evaluation"]["test"]["n"] == len(b.test)


@requires_cuda
def test_checkpoint_round_trip_and_prediction_recompute(tmp_path):
    b, cfg = toy_bundle(), toy_cfg(tmp_path)
    m = EXP.run_experiment(cfg, b, 430, log=lambda *a: None)
    d = EXP.run_dir(cfg, 430)
    # metrics recomputed from the saved predictions == stored metrics
    p = np.load(os.path.join(d, "predictions_test.npz"))
    re = classification_metrics(p["y_true"], p["y_pred"], 3)
    st = m["evaluation"]["test"]
    assert re["OA"] == st["OA"] and re["AA"] == st["AA"] and re["Kappa"] == st["Kappa"]
    assert re["confusion_matrix"] == st["confusion_matrix"]
    assert np.array_equal(p["coords"], b.test.source_pixels())
    # model_best.pt loaded into a fresh model reproduces the saved predictions exactly
    from training.evaluation import predict
    from utils.checkpoint import load_checkpoint
    fresh = UDFNet(6, 2, num_classes=3).cuda()
    ck = load_checkpoint(fresh, os.path.join(d, "model_best.pt"), map_location="cuda")
    assert ck["epoch"] == m["training"]["best_epoch"]
    again = predict(fresh, b.test, 200, "cuda")
    assert np.array_equal(again["y_pred"], p["y_pred"]) and np.array_equal(again["y_true"], p["y_true"])
    # checkpoint.pt (last epoch) restores model, optimizer and scheduler state dicts
    full = torch.load(os.path.join(d, "checkpoint.pt"), map_location="cuda", weights_only=True)
    opt = torch.optim.Adam(fresh.parameters(), lr=1e-4, weight_decay=1e-5)
    opt.load_state_dict(full["optimizer"])
    sch = ReduceLROnPlateau(opt, "max", patience=50, factor=0.3)
    sch.load_state_dict(full["scheduler"])
    assert full["epoch"] == m["training"]["epochs_run"]


@requires_cuda
def test_failure_recovery_restart_skip_and_stale(tmp_path):
    b, cfg = toy_bundle(), toy_cfg(tmp_path)
    d = EXP.run_dir(cfg, 430)
    os.makedirs(d + ".partial")                                       # simulate an interrupted run
    open(os.path.join(d + ".partial", "checkpoint.pt"), "w").close()
    m1 = EXP.run_experiment(cfg, b, 430, log=lambda *a: None)
    assert os.path.isdir(d + ".partial.failed-1") and os.path.isfile(os.path.join(d, "metrics.json"))
    assert not os.path.exists(d + ".partial")
    logs = []
    m2 = EXP.run_experiment(cfg, b, 430, log=logs.append)            # completed -> skipped
    assert m2 == json.load(open(os.path.join(d, "metrics.json"))) and logs and logs[0].startswith("[skip]")
    cfg2 = toy_cfg(tmp_path, max_epochs=1)                            # changed config -> old run moved aside
    m3 = EXP.run_experiment(cfg2, b, 430, log=lambda *a: None)
    assert os.path.isdir(d + ".stale-1") and m3["training"]["epochs_run"] == 1 and m1["training"]["epochs_run"] == 2


def test_config_hash_ignores_local_paths_and_seed_list():
    a = config_for("trento")
    b = json.loads(json.dumps({k: v for k, v in a.items() if not k.startswith("_")}))
    b["dataset"]["paths"]["hsi"] = "/somewhere/else.mat"
    b["experiment"]["seeds"] = [1]
    assert EXP.config_hash(a) == EXP.config_hash(b)
    b["train"]["lr"] = 2e-4
    assert EXP.config_hash(a) != EXP.config_hash(b)
    red = EXP.redacted_config(a)
    assert red["dataset"]["paths"]["hsi"] == "<local>"
