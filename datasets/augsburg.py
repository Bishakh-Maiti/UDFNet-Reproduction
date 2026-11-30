"""Augsburg (HSI 180 bands + SAR 4 channels, 7 classes, 332 x 485).

Files (Hong et al. HS-SAR benchmark): data_HS_LR.mat/data_HS_LR, data_SAR_HR.mat/data_SAR_HR,
TrainImage.mat/TrainImage (761 px), TestImage.mat/TestImage (77,533 px, stored as float32). data_DSM.mat is not used
(the paper uses HSI + SAR). Spec: docs/PHASE3A_DATASET_SPEC.md Sec. 1.
"""
from .scene import load_fixed_mask_scene


def load_scene(cfg):
    return load_fixed_mask_scene(cfg)
