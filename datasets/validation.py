"""Dataset validation checks, run at every load (spec Sec. 1-3; audit Sec. E).

Any failure raises ``DatasetValidationError``; nothing is silently corrected.
"""
import hashlib

import numpy as np


class DatasetValidationError(RuntimeError):
    pass


def _fail(problems, where):
    if problems:
        raise DatasetValidationError(f"[{where}] " + "; ".join(problems))


def mask_sha256(mask):
    a = np.ascontiguousarray(np.asarray(mask, dtype=np.int64))
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


def class_counts(labels, K):
    return np.bincount(np.asarray(labels, dtype=np.int64), minlength=K + 1)[1:K + 1].tolist()


def check_raw_scene(scene, cfg):
    d = cfg["dataset"]
    K, H, W = int(d["num_classes"]), int(d["height"]), int(d["width"])
    p = []
    if scene.hsi.shape != (H, W, int(d["hsi_bands"])):
        p.append(f"HSI shape {scene.hsi.shape} != {(H, W, d['hsi_bands'])}")
    R = 1 if scene.radar.ndim == 2 else scene.radar.shape[2]
    if scene.radar.shape[:2] != (H, W) or R != int(d["radar_bands"]):
        p.append(f"radar shape {scene.radar.shape} != {(H, W)} x {d['radar_bands']}")
    for nm, a in (("HSI", scene.hsi), ("radar", scene.radar)):
        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            p.append(f"{nm} has NaN/Inf")
    for nm, m in (("train", scene.train_mask), ("test", scene.test_mask)):
        if m.shape != (H, W):
            p.append(f"{nm} mask shape {m.shape} != {(H, W)} (modalities not co-registered with labels)")
        if m.min() < 0 or m.max() > K:
            p.append(f"{nm} labels outside 0..{K}")
    if np.any((scene.train_mask > 0) & (scene.test_mask > 0)):
        p.append("train and test masks overlap")
    trc, tec = class_counts(scene.train_mask.ravel(), K), class_counts(scene.test_mask.ravel(), K)
    if trc != list(d["expected_train_counts"]):
        p.append(f"train counts {trc} != paper {d['expected_train_counts']}")
    if tec != list(d["expected_test_counts"]):
        p.append(f"test counts {tec} != paper {d['expected_test_counts']}")
    if scene.labels_all is not None:
        union = (scene.train_mask > 0) | (scene.test_mask > 0)
        if not np.array_equal(union, scene.labels_all > 0):
            p.append("train u test != all labelled pixels")
    _fail(p, f"{d['name']} raw scene")


def check_cubes(cubes, cfg):
    d = cfg["dataset"]
    m, H, W = cubes.margin, int(d["height"]), int(d["width"])
    p = []
    for nm, cube, C in (("HSI", cubes.hsi, int(d["hsi_bands"])), ("radar", cubes.radar, int(d["radar_bands"]))):
        if cube.dtype != np.float32:
            p.append(f"{nm} cube dtype {cube.dtype} != float32")
        if cube.shape != (H + 2 * m, W + 2 * m, C):
            p.append(f"{nm} cube shape {cube.shape} != {(H + 2 * m, W + 2 * m, C)}")
        if not np.all(np.isfinite(cube)):
            p.append(f"{nm} cube has NaN/Inf")
        interior = cube[m:m + H, m:m + W]
        if float(interior.min()) != 0.0 or float(interior.max()) != 1.0:
            p.append(f"{nm} normalised range [{interior.min()}, {interior.max()}] != [0, 1]")
        border = np.concatenate([cube[:m].ravel(), cube[-m:].ravel(), cube[:, :m].ravel(), cube[:, -m:].ravel()])
        if np.any(border != 0):
            p.append(f"{nm} zero padding is not zero")
    if cubes.patch_size != int(d["patch_size"]):
        p.append(f"patch size {cubes.patch_size} != {d['patch_size']}")
    _fail(p, f"{d['name']} cubes")


def check_patch_centres(dataset, cubes, n_checks=25):
    """Centre of the un-augmented patch of a sample's source pixel equals the cube value at that pixel."""
    p = []
    coords = dataset.source_pixels()
    for n in np.linspace(0, len(coords) - 1, min(n_checks, len(coords))).astype(int):
        r, c = coords[n]
        h, s = cubes.patch(r, c)
        m = cubes.margin
        if not (np.array_equal(h[m, m], cubes.hsi[r + m, c + m]) and np.array_equal(s[m, m], cubes.radar[r + m, c + m])):
            p.append(f"sample {n}: patch centre != pixel ({r},{c})")
    _fail(p, "patch centres")


def check_clean_splits(bundle, scene, cfg):
    """Clean protocol: disjoint pixel sets, every augmented copy stays with its pixel, counts, val subset of train."""
    d = cfg["dataset"]
    K = int(d["num_classes"])
    p = []
    px = lambda ds: set(map(tuple, ds.source_pixels().tolist()))  # noqa: E731
    tr, va, te = px(bundle.train), px(bundle.val), px(bundle.test)
    fixed_train = set(zip(*[a.tolist() for a in np.nonzero(scene.train_mask)]))
    fixed_test = set(zip(*[a.tolist() for a in np.nonzero(scene.test_mask)]))
    if tr & va: p.append(f"{len(tr & va)} pixels in both train and validation")
    if tr & te: p.append(f"{len(tr & te)} pixels in both train and test")
    if va & te: p.append(f"{len(va & te)} pixels in both validation and test")
    if (tr | va) != fixed_train: p.append("train u validation != fixed training pixels")
    if te != fixed_test: p.append("test set != fixed test pixels")
    if len(bundle.train) != 3 * len(tr) or len(bundle.val) != 3 * len(va):
        p.append("train/validation do not contain exactly 3 variants per pixel")
    if len(bundle.test) != len(te):
        p.append("test set is not one un-augmented sample per pixel")
    for nm, ds in (("train", bundle.train), ("val", bundle.val), ("test", bundle.test)):
        lab = np.asarray(ds.labels)
        if lab.min() < 1 or lab.max() > K:
            p.append(f"{nm} labels outside 1..{K}")
    if class_counts(bundle.test.labels, K) != list(d["expected_test_counts"]):
        p.append("test class counts != paper")
    tv = [a + b for a, b in zip(class_counts(bundle.train.labels, K), class_counts(bundle.val.labels, K))]
    if tv != [3 * c for c in d["expected_train_counts"]]:
        p.append("3 x training counts != train + validation sample counts")
    _fail(p, f"{d['name']} clean splits")
