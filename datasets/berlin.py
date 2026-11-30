"""Berlin (HSI 244 bands + SAR 4 channels, 8 classes, 1723 x 476).

Files (Hong et al. HS-SAR benchmark): data_HS_LR.mat/data_HS_LR (float64), data_SAR_HR.mat/data_SAR_HR,
TrainImage.mat/TrainImage (2,820 px), TestImage.mat/TestImage (461,851 px). The raw HSI is 1.6 GB; it is normalised
and padded in row chunks (datasets.preprocessing.normalized_padded_cube) and test patches are extracted lazily
(materialised they would be ~55 GB). Spec: docs/PHASE3A_DATASET_SPEC.md Sec. 1-3.
"""
from .scene import load_fixed_mask_scene


def load_scene(cfg):
    return load_fixed_mask_scene(cfg)
