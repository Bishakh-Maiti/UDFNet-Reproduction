"""Trento-only DIAGNOSTIC: the intended released-code protocol (audit Sec. H.2, spec Sec. 5). Never a headline.

Reproduces the released data flow, including its train/test leakage, with lazy index-identical generation:

R1  gt = allgrd (all 30,214 labelled pixels), HSI / LiDAR channel 0
R2  global min-max per modality; pixel order = row-major scan of gt > 0 (createPosWithoutZero)
R3  x3 augmentation of EVERY labelled pixel, variants interleaved per pixel [orig, flip(+noise), rot90(k)]
R4  augmentation stream RandomState(aug_seed) over all labelled pixels (original call order; original unseeded)
R5  train/test split = the FIRST (shadowed) splitTrainTestSet: per class, shuffle(random_state=128), test = first
    count x 3 augmented samples (Table-4 test counts), then concatenate and shuffle(random_state=128)
R6  the offline .pt cache is replaced by lazy generation of the same samples, in the same order
R7  validation = train_test_split(test_size=0.2, random_state=128, stratify) on the augmented training samples
R8  evaluation sets: all labelled pixels (mainqmf, row-major) and, additionally, the fixed Table-4 test pixels
"""
import numpy as np
from sklearn.model_selection import train_test_split

from .augmentation import AugmentationStream, N_VARIANTS
from .base import AugmentedPatchDataset, PixelPatchDataset
from .preprocessing import create_pos_without_zero, split_by_class_counts

RELEASED_SPLIT_RANDOM_STATE = 128   # data_loader.build_datasets: splitTrainTestSet(..., randomState=128)


def released_index_split(y_aug, test_counts_per_class, val_ratio, val_random_state):
    """Index-level version of the released split chain. Returns (train_idx, val_idx, released_test_idx) into the
    augmented-sample array (sample s = 3 * pixel + variant), in the released order."""
    idx = np.arange(len(y_aug))
    test_spc = {c + 1: int(n) * N_VARIANTS for c, n in enumerate(test_counts_per_class)}
    i_tr, i_te, g_tr, _ = split_by_class_counts(idx, y_aug, test_spc, randomState=RELEASED_SPLIT_RANDOM_STATE)
    i_tr2, i_va2, _, _ = train_test_split(i_tr, g_tr, test_size=val_ratio, random_state=val_random_state,
                                          stratify=g_tr)
    return i_tr2, i_va2, i_te


def build_released_protocol(cfg, scene, cubes):
    from .dataset_registry import DatasetBundle, _check_augmentation_cfg
    d = cfg["dataset"]
    if d["name"] != "trento" or scene.labels_all is None:
        raise ValueError("the released-code diagnostic is defined for Trento only")
    aug_seed = _check_augmentation_cfg(d)
    S = cubes.patch_size
    gt = scene.labels_all
    pos = create_pos_without_zero(gt)                                       # R2
    ylab = gt[pos[:, 0], pos[:, 1]]
    stream = AugmentationStream(aug_seed, len(pos), (S, S, cubes.hsi_bands), (S, S, cubes.radar_bands))   # R3/R4
    y_aug = np.repeat(ylab, N_VARIANTS).astype(np.int8)                     # data_aug_single_batch label dtype
    i_tr, i_va, i_te = released_index_split(y_aug, d["expected_test_counts"], d["val_ratio"],
                                            d["val_random_state"])           # R5/R7
    mk = lambda ids: AugmentedPatchDataset(cubes, pos, ylab, stream, ids // N_VARIANTS, ids % N_VARIANTS)  # noqa
    train, val, released_test = mk(i_tr), mk(i_va), mk(i_te)
    tpos = create_pos_without_zero(scene.test_mask)
    extra = {"released_test": released_test,                                 # the released code's held-out samples
             "eval_all_labelled": PixelPatchDataset(cubes, pos, ylab),       # R8 (mainqmf)
             "test_fixed": PixelPatchDataset(cubes, tpos, scene.test_mask[tpos[:, 0], tpos[:, 1]])}
    tr_px = set((i_tr // N_VARIANTS).tolist()) | set((i_va // N_VARIANTS).tolist())
    te_px = set((i_te // N_VARIANTS).tolist())
    bundle = DatasetBundle(d["name"], "released_code_intended", cubes, train, val, None, extra)
    diag = {
        "released_leakage_source_pixels_in_train_or_val_and_released_test": len(tr_px & te_px),
        "fixed_test_pixels_with_copies_in_train_or_val": int(sum(
            1 for p_ in tr_px if scene.test_mask[pos[p_, 0], pos[p_, 1]] > 0)),
        "distinct_source_pixels_in_train_or_val": len(tr_px),
    }
    return bundle, {"aug_seed_all_labelled": aug_seed}, diag
