"""Dataset pipeline tests: parity with the ORIGINAL preprocessing functions, split counts, leakage, determinism,
validation failures and the Trento released-code diagnostic. Spec: docs/PHASE3A_DATASET_SPEC.md."""
import numpy as np
import pytest
import scipy.io as sio
import torch
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

from datasets.augmentation import AugmentationStream
from datasets.preprocessing import (normalized_padded_cube, minmax_normalize, addZeroPadding,
                                    create_pos_without_zero, split_by_class_counts)
from datasets.scene import RawScene
from datasets.trento_split import verify as verify_trento, TrentoSplitError
from datasets.validation import check_raw_scene, DatasetValidationError
from tests.data_fixtures import bundle_for, config_for, requires_data
from utils import original_repo

ORIG = original_repo.available()
needs_orig = pytest.mark.skipif(not ORIG, reason="original repository not found")

# Approved spec Sec. 3 table (pixels per class)
SPEC = {
    "trento": {"train_px": [103, 100, 84, 123, 147, 98], "val_px": [26, 25, 21, 31, 37, 24],
               "test_px": [3905, 2778, 374, 8969, 10317, 3052], "L": 63, "R": 1, "pad": (176, 610)},
    "augsburg": {"train_px": [117, 211, 17, 198, 41, 6, 18], "val_px": [29, 53, 4, 50, 11, 1, 5],
                 "test_px": [13361, 30065, 3830, 26609, 523, 1638, 1507], "L": 180, "R": 4, "pad": (342, 495)},
    "berlin": {"train_px": [355, 338, 399, 301, 265, 224, 238, 136], "val_px": [88, 85, 100, 75, 66, 56, 60, 34],
               "test_px": [54511, 268219, 19067, 58906, 17095, 13025, 24526, 6502], "L": 244, "R": 4,
               "pad": (1733, 486)},
}
NAMES = list(SPEC)


@pytest.fixture(scope="module")
def orig_dl():
    ns = {"np": np, "shuffle": shuffle}
    return original_repo.extract_functions(
        "data_loader.py", ["minmax_normalize", "addZeroPadding", "createImgCubeGenerator", "createPosWithoutZero",
                           "data_aug_single_batch"], ns)


@pytest.fixture(scope="module")
def orig_mt():
    return original_repo.extract_functions("main_test.py", ["minmax_normalize", "addZeroPadding"], {"np": np})


# ------------------------------------------------------------------ synthetic parity (no dataset files needed)
@needs_orig
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint16])
@pytest.mark.parametrize("rows", [1, 7, 64, 10_000])
def test_chunked_normalisation_bit_identical_to_original(orig_dl, dtype, rows):
    g = np.random.default_rng(3)
    a = (g.random((53, 29, 6)) * 5000 + 25).astype(dtype) if dtype == np.uint16 else \
        (g.standard_normal((53, 29, 6)) * 3 - 0.5).astype(dtype)
    ref = orig_dl["addZeroPadding"](orig_dl["minmax_normalize"](a), margin=5)
    got, info = normalized_padded_cube(a, 5, rows_per_chunk=rows)
    assert got.dtype == ref.dtype == np.float32 and np.array_equal(got, ref)
    assert info["normalized_dtype"] == str(orig_dl["minmax_normalize"](a).dtype)


@needs_orig
def test_2d_radar_normalise_then_reshape_matches_original(orig_dl):
    a = (np.random.default_rng(4).random((40, 30)) * 20).astype(np.float32)        # like Trento LiDAR
    ref = orig_dl["addZeroPadding"](orig_dl["minmax_normalize"](a).reshape((40, 30, 1)), margin=5)
    assert np.array_equal(normalized_padded_cube(a, 5, rows_per_chunk=7)[0], ref)


@needs_orig
def test_verbatim_ports_match_original(orig_dl):
    a = np.random.default_rng(5).random((20, 21, 3)).astype(np.float32)
    assert np.array_equal(minmax_normalize(a), orig_dl["minmax_normalize"](a))
    assert np.array_equal(addZeroPadding(a, 5), orig_dl["addZeroPadding"](a, 5))
    gt = np.random.default_rng(6).integers(0, 4, (30, 17))
    ref = np.array(orig_dl["createPosWithoutZero"](None, gt))
    assert np.array_equal(create_pos_without_zero(gt), ref)


@needs_orig
def test_split_by_class_counts_is_the_first_original_definition():
    ns = {"np": np, "shuffle": shuffle}
    first = original_repo.extract_function_occurrence("data_loader.py", "splitTrainTestSet", 0, ns)
    y = np.repeat(np.arange(1, 5), [30, 12, 21, 9]).astype(np.int8)
    X = np.arange(len(y))
    spc = {1: 10, 2: 4, 3: 7, 4: 3}
    for a, b in zip(split_by_class_counts(X, y, spc, 128), first(X, y, spc, randomState=128)):
        assert np.array_equal(a, b)


def test_check_raw_scene_rejects_bad_inputs():
    cfg = {"dataset": {"name": "toy", "num_classes": 2, "height": 4, "width": 5, "hsi_bands": 3, "radar_bands": 1,
                       "expected_train_counts": [1, 1], "expected_test_counts": [2, 1]}}
    tr = np.zeros((4, 5), np.int64); te = np.zeros((4, 5), np.int64)
    tr[0, 0], tr[0, 1] = 1, 2; te[1, 0], te[1, 1], te[2, 2] = 1, 1, 2
    good = RawScene("toy", np.ones((4, 5, 3), np.float32), np.ones((4, 5), np.float32), tr, te)
    check_raw_scene(good, cfg)
    for bad in (RawScene("toy", np.ones((4, 5, 2), np.float32), good.radar, tr, te),          # wrong bands
                RawScene("toy", good.hsi, np.full((4, 5), np.nan, np.float32), tr, te),       # NaN
                RawScene("toy", good.hsi, good.radar, tr, np.where(tr > 0, 1, te)),            # overlap
                RawScene("toy", good.hsi, good.radar, tr * 3, te)):                            # labels > K
        with pytest.raises(DatasetValidationError):
            check_raw_scene(bad, cfg)


def test_trento_split_verify_rejects_overlap():
    gt = np.zeros((3, 3), np.int64); gt[0, 0] = gt[1, 1] = gt[2, 2] = 1
    d = {"num_classes": 1, "expected_train_counts": [1], "expected_test_counts": [2]}
    verify_trento(np.array([[0, 0]]), np.array([[1, 1], [2, 2]]), gt, d)
    with pytest.raises(TrentoSplitError):
        verify_trento(np.array([[0, 0]]), np.array([[0, 0], [2, 2]]), gt, d)


# ------------------------------------------------------------------ real data: clean protocol
@requires_data(*NAMES)
@pytest.mark.parametrize("name", NAMES)
def test_clean_split_counts_shapes_and_items(name):
    b, s = bundle_for(name), SPEC[name]
    K = len(s["test_px"])
    px = lambda ds: np.bincount(ds.pixel_labels, minlength=K + 1)[1:].tolist()  # noqa: E731
    assert px(b.train) == s["train_px"] and px(b.val) == s["val_px"]
    assert b.info["class_counts"]["test"] == s["test_px"]
    assert b.info["class_counts"]["train"] == [3 * c for c in s["train_px"]]
    assert b.info["class_counts"]["val"] == [3 * c for c in s["val_px"]]
    assert b.cubes.hsi.shape == s["pad"] + (s["L"],) and b.cubes.radar.shape == s["pad"] + (s["R"],)
    for ds in (b.train, b.val, b.test):
        for j in (0, len(ds) // 2, len(ds) - 1):
            it = ds[j]
            assert it["HSI"].shape == (s["L"], 11, 11) and it["SAR"].shape == (s["R"], 11, 11)
            assert it["HSI"].dtype == torch.float32 and it["labels"].dtype == torch.int64
            assert 1 <= int(it["labels"]) <= K and int(it["indexes"]) == j
            assert torch.isfinite(it["HSI"]).all() and torch.isfinite(it["SAR"]).all()


@requires_data(*NAMES)
@pytest.mark.parametrize("name", NAMES)
def test_clean_no_pixel_leakage(name):
    b = bundle_for(name)
    sets = {k: set(map(tuple, getattr(b, k).source_pixels().tolist())) for k in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    # every variant of a pixel stays in its subset: 3 samples per source pixel, all in the same dataset
    for k in ("train", "val"):
        ds = getattr(b, k)
        _, counts = np.unique(ds.pixel_of, return_counts=True)
        assert len(counts) == len(ds.coords) and np.all(counts == 3)
    assert len(b.test) == len(sets["test"])                     # test never augmented


@requires_data(*NAMES)
@pytest.mark.parametrize("name", NAMES)
def test_clean_split_is_pixel_level_row_major_and_deterministic(name):
    b = bundle_for(name)
    d = config_for(name)["dataset"]
    # reconstruct the split independently from the fixed training mask
    tr_val = np.concatenate([b.train.coords, b.val.coords])
    order = np.lexsort((tr_val[:, 1], tr_val[:, 0]))
    pos = tr_val[order]                                        # row-major fixed training pixels
    y = np.concatenate([b.train.pixel_labels, b.val.pixel_labels])[order]
    i_tr, i_va = train_test_split(np.arange(len(y)), test_size=d["val_ratio"], random_state=d["val_random_state"],
                                  stratify=y)
    assert np.array_equal(pos[np.sort(i_tr)], b.train.coords) and np.array_equal(pos[np.sort(i_va)], b.val.coords)
    # streams are reproducible from the seeds alone
    S = b.cubes.patch_size
    for ds, seed in ((b.train, 430), (b.val, [430, 1])):
        n = min(50, len(ds.coords))
        st = AugmentationStream(seed, n, (S, S, b.cubes.hsi_bands), (S, S, b.cubes.radar_bands))
        assert np.array_equal(st.k, ds.stream.k[:n])
        for t in range(n):
            assert np.array_equal(st.states[t][1], ds.stream.states[t][1])


@requires_data("trento", "augsburg")
@pytest.mark.parametrize("name", ["trento", "augsburg"])
def test_full_rebuild_is_identical(name):
    from datasets import build_datasets
    a = bundle_for(name)
    b = build_datasets(config_for(name), log=lambda *x: None)
    assert np.array_equal(a.cubes.hsi, b.cubes.hsi) and np.array_equal(a.cubes.radar, b.cubes.radar)
    for k in ("train", "val", "test"):
        da, db = getattr(a, k), getattr(b, k)
        assert len(da) == len(db)
        for j in np.linspace(0, len(da) - 1, 60).astype(int):
            x, y = da[j], db[j]
            assert all(torch.equal(x[f], y[f]) for f in ("HSI", "SAR", "labels", "indexes"))


@needs_orig
@requires_data("trento", "augsburg")
@pytest.mark.parametrize("name", ["trento", "augsburg"])
def test_real_cubes_and_patches_match_original_data_loader(orig_dl, name):
    """Original minmax_normalize + createImgCubeGenerator over ALL labelled pixels == our cubes/patches."""
    cfg = config_for(name)
    p = cfg["dataset"]["paths"]
    b = bundle_for(name)
    hsi = sio.loadmat(p["hsi"])[p["hsi_key"]]
    rad = sio.loadmat(p["radar"])[p["radar_key"]]
    if name == "trento":
        rad = rad[..., p["radar_channel"]]
        hn, rn = orig_dl["minmax_normalize"](hsi), orig_dl["minmax_normalize"](rad).reshape((166, 600, 1))
    else:
        hn, rn = orig_dl["minmax_normalize"](hsi), orig_dl["minmax_normalize"](rad)
    assert np.array_equal(orig_dl["addZeroPadding"](hn, 5), b.cubes.hsi)
    assert np.array_equal(orig_dl["addZeroPadding"](rn, 5), b.cubes.radar)
    gt = np.zeros(hsi.shape[:2], np.int64)
    for ds in (b.train, b.val, b.test):
        gt[ds.coords[:, 0], ds.coords[:, 1]] = ds.pixel_labels
    pos = orig_dl["createPosWithoutZero"](None, gt)
    assert np.array_equal(np.array(pos), create_pos_without_zero(gt))
    gh = orig_dl["createImgCubeGenerator"](hn, gt, pos, 11, 64)
    gs = orig_dl["createImgCubeGenerator"](rn, gt, pos, 11, 64)
    k = 0
    for (bh, by), (bs, _) in zip(gh, gs):
        for i in range(len(by)):
            h, s = b.cubes.patch(*pos[k])
            assert np.array_equal(h, bh[i]) and np.array_equal(s, bs[i]) and int(by[i]) == gt[pos[k]]
            k += 1
    assert k == len(pos)


@requires_data("berlin")
def test_berlin_cube_values_match_formula():
    """Berlin is too large for a full original-function copy; spot-check 2,000 pixels (all bands) against the
    released formula with the global numpy min/max scalars, cast to float32."""
    cfg = config_for("berlin")
    p = cfg["dataset"]["paths"]
    b = bundle_for("berlin")
    hsi = sio.loadmat(p["hsi"])[p["hsi_key"]]
    amin, amax = np.min(hsi), np.max(hsi)
    g = np.random.default_rng(7)
    rr, cc = g.integers(0, 1723, 2000), g.integers(0, 476, 2000)
    exp = ((hsi[rr, cc] - amin) / (amax - amin)).astype(np.float32)
    assert np.array_equal(b.cubes.hsi[rr + 5, cc + 5], exp)
    del hsi


@needs_orig
@requires_data("trento")
def test_evaluation_patches_match_original_mainqmf_extraction(orig_mt):
    """main_test.mainqmf: float64 padding, idx from np.where(padded gt != 0), slice, FloatTensor(transpose)."""
    cfg = config_for("trento")
    p = cfg["dataset"]["paths"]
    diag = bundle_for("trento", "trento_repo_protocol")
    hsi = orig_mt["minmax_normalize"](sio.loadmat(p["hsi"])[p["hsi_key"]])
    rad = orig_mt["minmax_normalize"](sio.loadmat(p["radar"])[p["radar_key"]][..., 0]).reshape((166, 600, 1))
    gt = sio.loadmat(p["labels"])[p["labels_key"]]
    margin = 5
    hsi, rad = orig_mt["addZeroPadding"](hsi, margin), orig_mt["addZeroPadding"](rad, margin)
    gtp = np.pad(gt, ((margin, margin), (margin, margin)), "constant", constant_values=(0, 0))
    idx, idy = np.where(gtp != 0)
    ev = diag.extra["eval_all_labelled"]
    assert len(ev) == len(idx)
    for i in list(range(300)) + list(range(len(idx) - 300, len(idx))):
        th = torch.FloatTensor(np.array([hsi[idx[i] - margin:idx[i] + margin + 1,
                                             idy[i] - margin:idy[i] + margin + 1, :]]).transpose(0, 3, 1, 2))
        ts = torch.FloatTensor(np.array([rad[idx[i] - margin:idx[i] + margin + 1,
                                             idy[i] - margin:idy[i] + margin + 1, :]]).transpose(0, 3, 1, 2))
        it = ev[i]
        assert torch.equal(it["HSI"], th[0]) and torch.equal(it["SAR"], ts[0]) and int(it["labels"]) == gt[idx[i] - 5, idy[i] - 5]


# ------------------------------------------------------------------ real data: Trento released-code diagnostic
@needs_orig
@requires_data("trento")
def test_released_diagnostic_matches_original_chain():
    diag = bundle_for("trento", "trento_repo_protocol")
    cfg = config_for("trento", "trento_repo_protocol")
    d = cfg["dataset"]
    assert diag.protocol == "released_code_intended" and diag.test is None
    sizes = diag.info["sizes"]
    assert sizes == {"train": 1965, "val": 492, "released_test": 88185, "eval_all_labelled": 30214,
                     "test_fixed": 29395}
    assert diag.info["class_counts"]["released_test"] == [3 * c for c in d["expected_test_counts"]]
    # index chain == original first splitTrainTestSet + main.py's stratified val split, on the real labels
    ns = {"np": np, "shuffle": shuffle}
    first = original_repo.extract_function_occurrence("data_loader.py", "splitTrainTestSet", 0, ns)
    ev = diag.extra["eval_all_labelled"]
    y_aug = np.repeat(ev.pixel_labels, 3).astype(np.int8)
    idx = np.arange(len(y_aug))
    spc = {c + 1: n * 3 for c, n in enumerate(d["expected_test_counts"])}
    o_tr, o_te, g_tr, _ = first(idx, y_aug, spc, randomState=128)
    o_tr2, o_va2, _, _ = train_test_split(o_tr, g_tr, test_size=0.2, random_state=128, stratify=g_tr)
    for ds, ids in ((diag.train, o_tr2), (diag.val, o_va2), (diag.extra["released_test"], o_te)):
        assert np.array_equal(ds.pixel_of, ids // 3) and np.array_equal(ds.variant_of, ids % 3)
    # leakage of the released protocol is preserved (diagnostic only)
    assert diag.info["diagnostic"]["released_leakage_source_pixels_in_train_or_val_and_released_test"] > 0


@needs_orig
@requires_data("trento")
def test_released_diagnostic_augmentation_matches_original(orig_dl):
    """The diagnostic stream walks ALL labelled pixels: first 40 pixels == original pass with np.random.seed(430)."""
    diag = bundle_for("trento", "trento_repo_protocol")
    ev = diag.extra["eval_all_labelled"]
    n = 40
    H = np.stack([diag.cubes.patch(*ev.coords[t])[0] for t in range(n)])
    S = np.stack([diag.cubes.patch(*ev.coords[t])[1] for t in range(n)])
    np.random.seed(430)
    rh, rs, ry = orig_dl["data_aug_single_batch"](H, S, ev.pixel_labels[:n].astype(np.float32))
    st = diag.train.stream
    for j in range(3 * n):
        h, s = st.variant(j // 3, H[j // 3], S[j // 3], j % 3)
        assert np.array_equal(h, rh[j]) and np.array_equal(s, rs[j])


@requires_data("trento")
def test_clean_and_diagnostic_are_separate():
    clean, diag = bundle_for("trento"), bundle_for("trento", "trento_repo_protocol")
    assert clean.protocol == "fixed_split" and diag.protocol == "released_code_intended"
    assert clean.train.stream is not diag.train.stream
    assert len(clean.train) == 1965 and len(clean.val) == 492 and len(clean.test) == 29395
    assert "diagnostic" not in clean.info
