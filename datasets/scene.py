"""Raw scene container and the shared loader for datasets with fixed TrainImage/TestImage masks.

A ``RawScene`` holds the arrays exactly as ``scipy.io.loadmat`` returns them (no casting of image data), plus
label maps (int64, 0 = unlabelled, 1..K = class) for the fixed train and test pixels.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.io as sio

from utils.config import missing_paths


@dataclass
class RawScene:
    name: str
    hsi: np.ndarray                    # (H, W, L) as loaded
    radar: np.ndarray                  # (H, W, R) as loaded, or (H, W) for Trento LiDAR (single channel)
    train_mask: np.ndarray             # (H, W) int64 labels of the fixed training pixels
    test_mask: np.ndarray              # (H, W) int64 labels of the fixed test pixels
    labels_all: Optional[np.ndarray] = None   # Trento: allgrd (all labelled pixels; released-code gt.mat)
    sources: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def require_paths(cfg):
    missing = missing_paths(cfg)
    if missing:
        raise FileNotFoundError(
            f"dataset '{cfg['dataset']['name']}': paths not set: {missing}. Set them in configs/local_paths.yaml "
            f"(template: configs/local_paths.example.yaml) or with --set dataset.paths.<key>=<path>.")
    return cfg["dataset"]["paths"]


def load_mat_variable(path, key):
    data = sio.loadmat(path)
    if key not in data:
        raise KeyError(f"{path}: variable {key!r} not found (have {[k for k in data if not k.startswith('__')]})")
    return data[key]


def labels_to_int(mask, what):
    """Label map -> int64, after checking every value is an integer (Augsburg TestImage is stored as float32)."""
    mask = np.asarray(mask)
    if mask.dtype.kind == "f":
        if not np.all(np.isfinite(mask)) or not np.all(np.mod(mask, 1) == 0):
            raise ValueError(f"{what}: non-integral label values")
    return mask.astype(np.int64)


def load_fixed_mask_scene(cfg):
    """Augsburg / Berlin (Hong et al. HS-SAR benchmark files): HSI, SAR, TrainImage, TestImage."""
    p = require_paths(cfg)
    name = cfg["dataset"]["name"]
    hsi = load_mat_variable(p["hsi"], p["hsi_key"])
    radar = load_mat_variable(p["radar"], p["radar_key"])
    train = labels_to_int(load_mat_variable(p["train_labels"], p["train_labels_key"]), "train labels")
    test = labels_to_int(load_mat_variable(p["test_labels"], p["test_labels_key"]), "test labels")
    sources = {k: p[k] for k in ("hsi", "radar", "train_labels", "test_labels")}
    return RawScene(name=name, hsi=hsi, radar=radar, train_mask=train, test_mask=test, sources=sources,
                    meta={"split_source": "TrainImage/TestImage (fixed benchmark split)"})
