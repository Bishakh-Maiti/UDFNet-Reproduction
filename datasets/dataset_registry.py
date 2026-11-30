"""Single entry point: ``build_datasets(cfg)`` -> ``DatasetBundle`` for the configured dataset and protocol.

Protocols (``experiment.protocol``):
* ``fixed_split``            clean headline protocol (spec Sec. 3)
* ``released_code_intended`` Trento-only released-code diagnostic (spec Sec. 5; datasets/repo_protocol.py)

Clean protocol, in order (docs/PHASE3A_DATASET_SPEC.md Sec. 3-4):
1. fixed train / test pixels (TrainImage/TestImage, or recovered Trento coordinates);
2. pixel-level stratified 20 % validation split of the training pixels (row-major order, ``random_state=128``),
   BEFORE any augmentation -- every original pixel belongs to exactly one subset;
3. training subset augmented x3 with stream ``RandomState(aug_seed)`` over its pixels in row-major order;
4. validation subset augmented x3 with stream ``RandomState([aug_seed, 1])`` over its pixels in row-major order;
5. test = fixed test pixels in row-major order, never augmented.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import maximum_filter
from sklearn.model_selection import train_test_split

from . import trento, augsburg, berlin
from .augmentation import AugmentationStream, NOISE_LEVEL, N_VARIANTS
from .base import SceneCubes, AugmentedPatchDataset, PixelPatchDataset
from .preprocessing import normalized_padded_cube, create_pos_without_zero
from .validation import (check_raw_scene, check_cubes, check_clean_splits, check_patch_centres, class_counts,
                         mask_sha256)

LOADERS = {"trento": trento.load_scene, "augsburg": augsburg.load_scene, "berlin": berlin.load_scene}
PROTOCOLS = ("fixed_split", "released_code_intended")


@dataclass
class DatasetBundle:
    name: str
    protocol: str
    cubes: SceneCubes
    train: AugmentedPatchDataset
    val: AugmentedPatchDataset
    test: Optional[PixelPatchDataset] = None              # clean: fixed test pixels
    extra: dict = field(default_factory=dict)            # diagnostic: additional evaluation sets
    info: dict = field(default_factory=dict)


def _check_augmentation_cfg(d):
    a = d["augmentation"]
    if int(a["copies"]) != N_VARIANTS or float(a["noise_std"]) != NOISE_LEVEL:
        raise ValueError("augmentation is fixed by the released code (3 copies, noise 0.02); config disagrees: "
                         f"{a}")
    return a["aug_seed"]


def _status(scene, r, c):
    if scene.train_mask[r, c]:
        return "train"
    if scene.test_mask[r, c]:
        return "test"
    return "unlabelled"


def preprocessing_info(scene, hinfo, rinfo, patch_size):
    """Transductive-preprocessing record (audit H.3): where the global min/max come from, and how many test pixels
    fall inside at least one training window. No labels are used by the preprocessing itself."""
    info = {"normalization": "global_minmax_full_image", "uses_test_covariates": True, "uses_test_labels": False,
            "hsi": dict(hinfo), "radar": dict(rinfo)}
    for nm, a in (("hsi", scene.hsi), ("radar", scene.radar)):
        a3 = a if a.ndim == 3 else a[..., None]
        for which, fn in (("argmin", np.argmin), ("argmax", np.argmax)):
            r, c, ch = np.unravel_index(fn(a3), a3.shape)
            info[nm][which] = {"row": int(r), "col": int(c), "channel": int(ch), "pixel_set": _status(scene, r, c)}
    win = maximum_filter((scene.train_mask > 0).astype(np.uint8), size=patch_size, mode="constant") > 0
    n_test = int((scene.test_mask > 0).sum())
    n_in = int(((scene.test_mask > 0) & win).sum())
    info["fixed_test_pixels_inside_fixed_training_windows"] = {
        "count": n_in, "of": n_test, "percent": 100.0 * n_in / n_test,
        "description": (f"number of FIXED-split (paper table) test pixels lying inside the {patch_size}x{patch_size} "
                        "patch window of at least one FIXED-split training pixel (training + validation subsets "
                        "together); computed from the fixed masks for every protocol")}
    return info


def load_cubes(cfg, log=print):
    """Load, validate and preprocess a scene. Returns (scene, cubes, preprocessing_info); raw image arrays are
    released from ``scene`` after preprocessing to bound memory (Berlin raw HSI = 1.6 GB)."""
    d = cfg["dataset"]
    name = d["name"]
    loader = LOADERS[name]
    scene = loader(cfg, log=log) if name == "trento" else loader(cfg)
    check_raw_scene(scene, cfg)
    m = (int(d["patch_size"]) - 1) // 2
    hsi_pad, hinfo = normalized_padded_cube(scene.hsi, m)
    rad_pad, rinfo = normalized_padded_cube(scene.radar, m)
    pre = preprocessing_info(scene, hinfo, rinfo, int(d["patch_size"]))
    scene.meta["raw_shapes"] = {"hsi": list(scene.hsi.shape), "radar": list(scene.radar.shape)}
    scene.meta["raw_dtypes"] = {"hsi": str(scene.hsi.dtype), "radar": str(scene.radar.dtype)}
    scene.hsi = scene.radar = None
    cubes = SceneCubes(hsi_pad, rad_pad, d["patch_size"])
    check_cubes(cubes, cfg)
    return scene, cubes, pre


def build_clean(cfg, scene, cubes):
    d = cfg["dataset"]
    aug_seed = _check_augmentation_cfg(d)
    S = cubes.patch_size
    hs, ss = (S, S, cubes.hsi_bands), (S, S, cubes.radar_bands)
    pos = create_pos_without_zero(scene.train_mask)                    # row-major
    y = scene.train_mask[pos[:, 0], pos[:, 1]]
    idx_tr, idx_va = train_test_split(np.arange(len(y)), test_size=d["val_ratio"],
                                      random_state=d["val_random_state"], stratify=y)
    sub_tr, sub_va = np.sort(idx_tr), np.sort(idx_va)                  # row-major within each subset
    train = AugmentedPatchDataset.all_variants(cubes, pos[sub_tr], y[sub_tr],
                                               AugmentationStream(aug_seed, len(sub_tr), hs, ss))
    val = AugmentedPatchDataset.all_variants(cubes, pos[sub_va], y[sub_va],
                                             AugmentationStream([aug_seed, 1], len(sub_va), hs, ss))
    tpos = create_pos_without_zero(scene.test_mask)
    test = PixelPatchDataset(cubes, tpos, scene.test_mask[tpos[:, 0], tpos[:, 1]])
    return train, val, test, {"aug_seed_train": aug_seed, "aug_seed_val": [aug_seed, 1]}


def build_datasets(cfg, log=print):
    d = cfg["dataset"]
    protocol = cfg["experiment"]["protocol"]
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    scene, cubes, pre = load_cubes(cfg, log=log)
    K = int(d["num_classes"])
    diag = None
    if protocol == "fixed_split":
        train, val, test, seeds = build_clean(cfg, scene, cubes)
        bundle = DatasetBundle(d["name"], protocol, cubes, train, val, test)
        check_clean_splits(bundle, scene, cfg)
        for ds in (train, val, test):
            check_patch_centres(ds, cubes)
    else:
        from .repo_protocol import build_released_protocol
        bundle, seeds, diag = build_released_protocol(cfg, scene, cubes)
        for ds in [bundle.train, bundle.val] + list(bundle.extra.values()):
            check_patch_centres(ds, cubes)
    sets = {"train": bundle.train, "val": bundle.val}
    if bundle.test is not None:
        sets["test"] = bundle.test
    sets.update(bundle.extra)
    bundle.info = {
        "dataset": d["name"], "protocol": protocol, "augmentation_seeds": seeds,
        "raw_shapes": scene.meta["raw_shapes"], "raw_dtypes": scene.meta["raw_dtypes"],
        "padded_shapes": {"hsi": list(cubes.hsi.shape), "radar": list(cubes.radar.shape)},
        "patch_shapes_chw": {"hsi": [cubes.hsi_bands, cubes.patch_size, cubes.patch_size],
                             "radar": [cubes.radar_bands, cubes.patch_size, cubes.patch_size]},
        "sizes": {k: len(v) for k, v in sets.items()},
        "source_pixels": {k: len(set(map(tuple, v.source_pixels().tolist()))) for k, v in sets.items()},
        "class_counts": {k: class_counts(v.labels, K) for k, v in sets.items()},
        "preprocessing": pre,
        "test_mask_sha256": mask_sha256(scene.test_mask), "train_mask_sha256": mask_sha256(scene.train_mask),
        "split_source": scene.meta.get("split_source"),
    }
    if "split_provenance" in scene.meta:
        bundle.info["split_provenance"] = scene.meta["split_provenance"]
    if diag is not None:
        bundle.info["diagnostic"] = diag
    return bundle
