"""Parameter / buffer / MAC accounting for UDFNet.

Reference numbers were measured on the ORIGINAL ``Netqmf`` (audit Sec. D) and are asserted exactly by
tests/test_param_count.py and scripts/verify_parameters.py. The paper (Table 9) reports them rounded to 0.01M.
"""
from collections import OrderedDict

import torch

# (hsi_bands, radar_bands, num_classes) -> exact count measured on the original Netqmf
EXPECTED_TOTAL = {
    "trento": 931_514,
    "augsburg": 947_003,
    "berlin": 955_324,
    "muufl": 932_415,  # reference only (out of scope)
}
DATASET_DIMS = {
    "trento": (63, 1, 6),
    "augsburg": (180, 4, 7),
    "berlin": (244, 4, 8),
    "muufl": (64, 2, 11),
}
PAPER_TABLE9_PARAMS_M = {"trento": 0.93, "augsburg": 0.95, "berlin": 0.96, "muufl": 0.93}
PAPER_TABLE9_FLOPS_M = {"trento": 126.28, "augsburg": 128.14, "berlin": 129.14, "muufl": 126.32}
EXPECTED_BUFFERS = 4_383  # BN running_mean/var/num_batches_tracked; NOT counted as parameters

# Modules whose size does not depend on the dataset (hidden = 128)
CONSTANT_MODULES = OrderedDict([
    ("conv1", 147_456),
    ("bn1", 512),
    ("layer", 55_057),
    ("ccnet", 20_641),
    ("Attention", 41_344),
    ("SCConv", 624_128),
    ("alpha", 2),
])
LAYER_BLOCKS = {"layer.0": 54_272, "layer.1": 785}


def expected_breakdown(hsi_bands, radar_bands, num_classes, hidden=128):
    """Closed-form per-module counts (hidden = 128) of the released architecture."""
    d = OrderedDict()
    d["conv_00"] = hidden * hsi_bands + 2 * hidden        # 1x1 conv (no bias) + BN(weight, bias)
    d["conv_11"] = hidden * radar_bands + 2 * hidden
    d["conv1"] = CONSTANT_MODULES["conv1"]
    d["bn1"] = CONSTANT_MODULES["bn1"]
    d["layer"] = CONSTANT_MODULES["layer"]
    d["classifier"] = (2 * hidden * hidden + hidden) + (hidden * num_classes + num_classes)
    d["Attention"] = CONSTANT_MODULES["Attention"]
    d["SCConv"] = CONSTANT_MODULES["SCConv"]
    d["alpha"] = CONSTANT_MODULES["alpha"]
    d["ccnet"] = CONSTANT_MODULES["ccnet"]
    d["total"] = sum(d.values())
    return d


def count_parameters(model):
    params = list(model.parameters())
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    buffers = sum(b.numel() for b in model.buffers())
    unique_storages = len({p.data_ptr() for p in params})
    return {"total": total, "trainable": trainable, "buffers": buffers,
            "num_tensors": len(params), "unique_tensors": unique_storages}


def module_breakdown(model):
    """Per top-level child module + direct root parameters (e.g. ``alpha``), plus per-block for ``layer``."""
    out = OrderedDict()
    for name, p in model.named_parameters(recurse=False):
        out[name] = p.numel()
    for name, child in model.named_children():
        n = sum(p.numel() for p in child.parameters())
        if n or name not in ("relu",):
            out[name] = n
    if hasattr(model, "layer"):
        for i, blk in enumerate(model.layer):
            out[f"layer.{i}"] = sum(p.numel() for p in blk.parameters())
    return out


def count_macs(model, hsi_bands, radar_bands, patch_size=11, device="cpu"):
    """Multiply-accumulates for a single sample, via torch.utils.flop_counter (FLOPs / 2)."""
    from torch.utils.flop_counter import FlopCounterMode
    was_training = model.training
    model.eval()
    x = torch.randn(1, hsi_bands, patch_size, patch_size, device=device)
    y = torch.randn(1, radar_bands, patch_size, patch_size, device=device)
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        model(x, y)
    model.train(was_training)
    return fc.get_total_flops() / 2
