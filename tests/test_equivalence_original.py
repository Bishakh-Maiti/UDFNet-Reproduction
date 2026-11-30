"""Bit-level equivalence with the ORIGINAL released code (read-only import). Requires CUDA + the original repo."""
import math
import os

import pytest

from tests.conftest import requires_cuda
from utils import original_repo

pytestmark = [requires_cuda,
              pytest.mark.skipif(not original_repo.available(), reason="original repository not found")]

DATASETS = ["trento", "augsburg", "berlin"]


@pytest.mark.parametrize("name", DATASETS)
def test_model_equivalent(name):
    from utils.equivalence import check_model
    r = check_model(name)
    assert r["param_names_shapes_equal"] and r["buffer_names_shapes_equal"]
    assert r["eval_max_abs_diff"] == 0
    assert r["train_out_max_abs_diff"] == 0
    assert r["grad_max_abs_diff"] == 0
    assert r["running_stats_max_abs_diff"] == 0
    assert r["alpha_grad_is_none"]


@pytest.mark.parametrize("name", DATASETS)
def test_losses_and_history_equivalent(name):
    from utils.equivalence import check_losses
    rows = check_losses(name)
    assert all(r["loss_diff"] == 0 and r["grad_max_abs_diff"] == 0 and r["history_diff"] == 0 for r in rows)
    # released behaviour: first-batch ranking loss is NaN (0/0 normalisation) but gradients stay finite
    assert math.isnan(rows[0]["loss_orig"]) and math.isnan(rows[0]["loss_ours"])
    assert all(r["grads_finite"] for r in rows)
    assert all(math.isfinite(r["loss_ours"]) for r in rows[1:])


@pytest.mark.parametrize("name", DATASETS)
def test_macs_equal(name):
    from utils.equivalence import check_macs
    mo, mn = check_macs(name)
    assert mo == mn


def test_original_repo_not_modified_by_imports():
    root = original_repo.original_repo_path()
    for dirpath, dirnames, filenames in os.walk(root):
        assert "__pycache__" not in dirnames, dirpath
        assert not any(f.endswith(".pyc") for f in filenames), dirpath
