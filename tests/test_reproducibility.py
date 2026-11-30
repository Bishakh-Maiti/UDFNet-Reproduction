"""Run-level determinism on real data (Phase 4A Sec. 8 item 7): the same seed twice gives identical training logs,
best checkpoints, predictions and metrics; a different seed gives different ones."""
import csv
import os

import numpy as np
import pytest
import torch

from tests.conftest import requires_cuda
from tests.data_fixtures import bundle_for, config_for, requires_data
from training import experiment as EXP


def _run(root, seed, epochs):
    cfg = config_for("trento")
    cfg["train"]["max_epochs"] = epochs
    m = EXP.run_experiment(cfg, bundle_for("trento"), seed, root=str(root), log=lambda *a: None)
    d = EXP.run_dir(cfg, seed, str(root))
    log = list(csv.DictReader(open(os.path.join(d, "train_log.csv"), encoding="utf-8")))
    best = torch.load(os.path.join(d, "model_best.pt"), map_location="cpu", weights_only=True)["state_dict"]
    pred = np.load(os.path.join(d, "predictions_test.npz"))["y_pred"]
    return m, log, best, pred


@requires_cuda
@requires_data("trento")
def test_same_seed_bitwise_reproducible_and_seeds_differ(tmp_path):
    m1, l1, b1, p1 = _run(tmp_path / "a", 430, 3)
    m2, l2, b2, p2 = _run(tmp_path / "b", 430, 3)
    assert l1 == l2                                                   # every logged number, every epoch
    assert all(torch.equal(b1[k], b2[k]) for k in b1)
    assert np.array_equal(p1, p2)
    assert m1["evaluation"] == m2["evaluation"] and m1["training"] == m2["training"]
    m3, l3, b3, p3 = _run(tmp_path / "c", 431, 3)
    assert l3 != l1 and not all(torch.equal(b1[k], b3[k]) for k in b1)
