"""Trento (HSI 63 bands + LiDAR 1 channel, 6 classes, 166 x 600).

Files: Italy_hsi.mat/data (float32), Italy_lidar.mat/data (166 x 600 x 2; channel 0 is the LiDAR used by MFT and
by the released model, audit H.1), allgrd.mat/mask_test (all 30,214 labelled pixels = the released code's gt.mat).
The fixed Table-4 split is recovered from the MFT patch files (datasets/trento_split.py).
"""
import numpy as np

from .scene import RawScene, require_paths, load_mat_variable, labels_to_int
from . import trento_split


def load_scene(cfg, log=print):
    p = require_paths(cfg)
    hsi = load_mat_variable(p["hsi"], p["hsi_key"])
    lidar_all = load_mat_variable(p["radar"], p["radar_key"])
    ch = int(p["radar_channel"])
    if lidar_all.ndim != 3 or not (0 <= ch < lidar_all.shape[2]):
        raise ValueError(f"LiDAR array {lidar_all.shape} has no channel {ch}")
    radar = lidar_all[..., ch]                                 # 2-D, normalised then reshaped (original order)
    gt = labels_to_int(load_mat_variable(p["labels"], p["labels_key"]), "allgrd")
    train_c, test_c, prov = trento_split.load_or_recover(cfg, log=log)
    train = np.zeros_like(gt); test = np.zeros_like(gt)
    train[train_c[:, 0], train_c[:, 1]] = gt[train_c[:, 0], train_c[:, 1]]
    test[test_c[:, 0], test_c[:, 1]] = gt[test_c[:, 0], test_c[:, 1]]
    sources = {"hsi": p["hsi"], "radar": p["radar"], "labels": p["labels"], "mft_dir": p["mft_dir"]}
    return RawScene(name="trento", hsi=hsi, radar=radar, train_mask=train, test_mask=test, labels_all=gt,
                    sources=sources,
                    meta={"split_source": "MFT patch files -> recovered coordinates (audit H.1)",
                          "lidar_raw_shape": list(lidar_all.shape), "radar_channel": ch,
                          "split_provenance": prov})
