"""Exact-equivalence tests of the lazy augmentation (spec Sec. 4.3, checks A-E) against the ORIGINAL released
functions, compiled read-only from UDFNet-Original/data_loader.py (nothing else in that file is executed)."""
import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

from datasets.augmentation import AugmentationStream, materialize_sequential
from datasets.base import AugmentedPatchDataset, SceneCubes
from datasets.repo_protocol import released_index_split
from utils import original_repo

pytestmark = pytest.mark.skipif(not original_repo.available(), reason="original repository not found")

N, P, L, R, K = 97, 11, 5, 2, 3
SEEDS = [430, 431, 439, [430, 1]]


@pytest.fixture(scope="module")
def orig():
    ns = {"np": np, "shuffle": shuffle}
    fns = original_repo.extract_functions("data_loader.py", ["data_aug_single_batch"], ns)
    fns["splitTrainTestSet_first"] = original_repo.extract_function_occurrence("data_loader.py", "splitTrainTestSet",
                                                                               0, dict(ns))
    assert fns["splitTrainTestSet_first"].__original_lineno__ == 49
    return fns


@pytest.fixture(scope="module")
def synth():
    g = np.random.default_rng(0)            # independent generator: never touches np.random's global state
    return (g.random((N, P, P, L)).astype(np.float32), g.random((N, P, P, R)).astype(np.float32),
            g.integers(1, K + 1, N).astype(np.float32))


def original_pass(orig, seed, H, S, Y, batch):
    np.random.seed(seed)
    out = [orig["data_aug_single_batch"](H[s:s + batch], S[s:s + batch], Y[s:s + batch]) for s in range(0, len(H), batch)]
    return tuple(np.concatenate([o[i] for o in out]) for i in range(3))


def lazy_all(stream, H, S, Y, order=None):
    n = 3 * len(H)
    res = {}
    for j in (range(n) if order is None else order):
        h, s = stream.variant(j // 3, H[j // 3], S[j // 3], j % 3)
        res[j] = (h, s, np.int8(Y[j // 3]))
    return (np.stack([res[j][0] for j in range(n)]), np.stack([res[j][1] for j in range(n)]),
            np.array([res[j][2] for j in range(n)], dtype=np.int8))


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


@pytest.mark.parametrize("seed", SEEDS)
def test_A_batching_does_not_change_original_sequence(orig, synth, seed):
    ref = original_pass(orig, seed, *synth, 64)
    for b in (1, 7, 50, N):
        assert all(same(x, y) for x, y in zip(ref, original_pass(orig, seed, *synth, b))), b


@pytest.mark.parametrize("seed", SEEDS)
def test_B_lazy_equals_materialised_sequential(synth, seed):
    stream = AugmentationStream(seed, N, (P, P, L), (P, P, R))
    assert all(same(x, y) for x, y in zip(materialize_sequential(seed, *synth), lazy_all(stream, *synth)))


@pytest.mark.parametrize("seed", SEEDS)
def test_C_lazy_equals_original_data_aug_single_batch(orig, synth, seed):
    stream = AugmentationStream(seed, N, (P, P, L), (P, P, R))
    assert all(same(x, y) for x, y in zip(original_pass(orig, seed, *synth, 64), lazy_all(stream, *synth)))


@pytest.mark.parametrize("seed", SEEDS)
def test_D_random_access_order(synth, seed):
    stream = AugmentationStream(seed, N, (P, P, L), (P, P, R))
    perm = np.random.default_rng(1).permutation(3 * N)
    assert all(same(x, y) for x, y in zip(materialize_sequential(seed, *synth), lazy_all(stream, *synth, perm)))
    # cached k equals the regenerated k
    assert all(stream.regenerate_k(t) == stream.k[t] for t in range(N))


def test_D_dataset_item_access_order_independent(synth):
    """Through the Dataset class: items fetched twice / in any order are identical."""
    H, S, Y = synth
    cube_h = np.zeros((N * P, P, L), np.float32); cube_s = np.zeros((N * P, P, R), np.float32)
    for i in range(N):                                    # stack patches vertically into a fake 'padded cube'
        cube_h[i * P:(i + 1) * P] = H[i]; cube_s[i * P:(i + 1) * P] = S[i]
    cubes = SceneCubes(cube_h, cube_s, P)
    coords = np.array([[i * P, 0] for i in range(N)])
    ds = AugmentedPatchDataset.all_variants(cubes, coords, Y.astype(np.int64), AugmentationStream(430, N, (P, P, L), (P, P, R)))
    a = [ds[j]["HSI"].numpy() for j in range(len(ds))]
    b = {j: ds[j]["HSI"].numpy() for j in np.random.default_rng(2).permutation(len(ds))}
    assert all(np.array_equal(a[j], b[j]) for j in range(len(ds)))
    ref = materialize_sequential(430, H, S, Y)[0]
    assert all(np.array_equal(a[j], np.transpose(ref[j], (2, 0, 1))) for j in range(len(ds)))


def test_E_released_diagnostic_index_pipeline_equals_original(orig, synth):
    H, S, Y = synth
    X_h, X_s, y_aug = original_pass(orig, 430, H, S, Y, 64)          # augment ALL pixels first (original)
    test_counts = [3, 4, 2]                                           # per class, x3 inside the split
    spc = {c + 1: n * 3 for c, n in enumerate(test_counts)}
    split = orig["splitTrainTestSet_first"]
    Xtr_h, Xte_h, gtr, gte = split(X_h, y_aug, spc, randomState=128)
    Xtr_s, Xte_s, _, _ = split(X_s, y_aug, spc, randomState=128)
    h_tr, h_va, g_tr, g_va = train_test_split(Xtr_h, gtr, test_size=0.2, random_state=128, stratify=gtr)
    s_tr, s_va, _, _ = train_test_split(Xtr_s, gtr, test_size=0.2, random_state=128, stratify=gtr)
    i_tr, i_va, i_te = released_index_split(y_aug, test_counts, 0.2, 128)
    stream = AugmentationStream(430, N, (P, P, L), (P, P, R))
    gen = lambda ids: tuple(np.stack(z) for z in zip(*[stream.variant(j // 3, H[j // 3], S[j // 3], j % 3)  # noqa
                                                         for j in ids]))
    for ids, (rh, rs, ry) in ((i_tr, (h_tr, s_tr, g_tr)), (i_va, (h_va, s_va, g_va)), (i_te, (Xte_h, Xte_s, gte))):
        gh, gs = gen(ids)
        assert same(gh, rh) and same(gs, rs) and np.array_equal(y_aug[ids], ry)
    # the original protocol's leakage is reproduced, not removed
    assert len(set(((np.concatenate([i_tr, i_va])) // 3).tolist()) & set((i_te // 3).tolist())) > 0


def test_streams_are_distinct_and_deterministic():
    a, b, c = (AugmentationStream(s, 5, (P, P, L), (P, P, R)) for s in (430, [430, 1], 430))
    assert np.array_equal(a.k, c.k) and all(np.array_equal(x[1], y[1]) for x, y in zip(a.states, c.states))
    assert not all(np.array_equal(x[1], y[1]) for x, y in zip(a.states, b.states))


# ---------------------------------------------------------------- real data (needs local dataset paths)
from tests.data_fixtures import bundle_for, requires_data  # noqa: E402


@requires_data("trento", "augsburg", "berlin")
@pytest.mark.parametrize("name", ["trento", "augsburg", "berlin"])
@pytest.mark.parametrize("subset,seed", [("train", 430), ("val", [430, 1])])
def test_real_patches_lazy_equals_original(orig, name, subset, seed):
    """First 40 pixels of each clean stream: our dataset samples == original data_aug_single_batch after
    np.random.seed(seed) on the same (original-layout) real patches."""
    b = bundle_for(name)
    ds = getattr(b, subset)
    n = 40
    H = np.stack([b.cubes.patch(*ds.coords[t])[0] for t in range(n)])
    S = np.stack([b.cubes.patch(*ds.coords[t])[1] for t in range(n)])
    Y = ds.pixel_labels[:n].astype(np.float32)
    rh, rs, ry = original_pass(orig, seed, H, S, Y, 64)
    for j in range(3 * n):
        h, s, y = ds.sample_arrays(j)
        assert np.array_equal(h, rh[j]) and np.array_equal(s, rs[j]) and y == int(ry[j]), (name, subset, j)
