"""Exact parameter-count tests (audit Sec. D / H.5). Values were measured on the original Netqmf."""
import os

import pytest

from models import build_model, UDFNet
from utils.config import load_config, REPO_ROOT
from utils.parameter_count import (EXPECTED_TOTAL, EXPECTED_BUFFERS, LAYER_BLOCKS, PAPER_TABLE9_PARAMS_M,
                                   count_parameters, module_breakdown, expected_breakdown)

DATASETS = ["trento", "augsburg", "berlin"]

# Module-wise table from the approved specification (H.5) -- written out literally on purpose.
SPEC_TABLE = {
    "trento":   {"conv_00": 8_320,  "conv_11": 384, "classifier": 33_670, "total": 931_514},
    "augsburg": {"conv_00": 23_296, "conv_11": 768, "classifier": 33_799, "total": 947_003},
    "berlin":   {"conv_00": 31_488, "conv_11": 768, "classifier": 33_928, "total": 955_324},
}
SPEC_CONSTANT = {"conv1": 147_456, "bn1": 512, "layer": 55_057, "layer.0": 54_272, "layer.1": 785,
                 "ccnet": 20_641, "Attention": 41_344, "SCConv": 624_128, "alpha": 2}


def _model(name):
    cfg = load_config(os.path.join(REPO_ROOT, "configs", f"{name}.yaml"))
    return build_model(cfg["dataset"], cfg["model"]), cfg


@pytest.mark.parametrize("name", DATASETS)
def test_total_and_trainable_exact(name):
    model, _ = _model(name)
    c = count_parameters(model)
    assert c["total"] == EXPECTED_TOTAL[name] == SPEC_TABLE[name]["total"]
    assert c["trainable"] == c["total"]
    assert c["buffers"] == EXPECTED_BUFFERS


@pytest.mark.parametrize("name", DATASETS)
def test_module_breakdown_exact(name):
    model, _ = _model(name)
    got = module_breakdown(model)
    for k, v in SPEC_CONSTANT.items():
        assert got[k] == v, k
    for k in ("conv_00", "conv_11", "classifier"):
        assert got[k] == SPEC_TABLE[name][k], k
    top = [k for k in got if "." not in k]
    assert sum(got[k] for k in top) == SPEC_TABLE[name]["total"]


@pytest.mark.parametrize("name", DATASETS)
def test_closed_form(name):
    model, cfg = _model(name)
    d = cfg["dataset"]
    L, R, K = d["hsi_bands"], d["radar_bands"], d["num_classes"]
    dataset_dependent = 128 * L + 256 + 128 * R + 256 + 129 * K
    constant = sum(v for k, v in SPEC_CONSTANT.items() if "." not in k) + (2 * 128 * 128 + 128)
    assert dataset_dependent + constant == count_parameters(model)["total"]
    assert expected_breakdown(L, R, K)["total"] == count_parameters(model)["total"]


@pytest.mark.parametrize("name", DATASETS)
def test_rounds_to_paper_table9(name):
    model, _ = _model(name)
    assert round(count_parameters(model)["total"] / 1e6, 2) == PAPER_TABLE9_PARAMS_M[name]


@pytest.mark.parametrize("name", DATASETS)
def test_no_duplicated_parameters(name):
    model, _ = _model(name)
    c = count_parameters(model)
    assert c["unique_tensors"] == c["num_tensors"]
    names = [n for n, _ in model.named_parameters()]
    assert len(names) == len(set(names))


def test_layer_block_quirk_midplanes():
    m = UDFNet(63, 1, num_classes=6)
    assert m.layer[0].midplane == 64
    assert m.layer[1].midplane == 1          # released quirk: expansion=planes for blocks after the first
    for k, v in LAYER_BLOCKS.items():
        assert module_breakdown(m)[k] == v
