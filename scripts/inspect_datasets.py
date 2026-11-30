"""Dataset pipeline report (Phase 3): shapes, dtypes, counts, class distributions, augmentation settings,
normalisation statistics, transductive footprint, overlap statistics, deterministic-augmentation fingerprints,
parity/verification results (from the test suite) and unresolved limitations.

    python scripts/inspect_datasets.py [--json results/dataset_report.json]

Reproducible by construction: no timestamps, timings, absolute paths, cache states or machine details; keys sorted.
Determinism: every bundle is built TWICE from scratch and its SHA-256 fingerprint (coordinates, labels, RNG states and
60 evenly spaced samples per set) must be identical. Parity results come from running the listed tests in-process.
"""
import argparse
import gc
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from datasets import build_datasets  # noqa: E402
from utils.config import load_config  # noqa: E402

REPORT_VERSION = 1
CLEAN = ["trento", "augsburg", "berlin"]
DIAG = "trento_repo_protocol"

# (test function, scope, what exactly is compared). "full" = every element / sample of the stated object;
# "spot" = a stated subset. Outcomes are filled in by running the tests.
CHECKS = [
    ("tests/test_datasets.py::test_chunked_normalisation_bit_identical_to_original", "full",
     "synthetic float32/float64/uint16 arrays, chunk sizes 1/7/64/10000: chunked normalise+pad == original "
     "addZeroPadding(minmax_normalize(a)) for every element, dtype included"),
    ("tests/test_datasets.py::test_2d_radar_normalise_then_reshape_matches_original", "full",
     "synthetic 2-D (LiDAR-like) array: normalise-then-reshape order == original, every element"),
    ("tests/test_datasets.py::test_verbatim_ports_match_original", "full",
     "synthetic inputs: minmax_normalize, addZeroPadding, createPosWithoutZero ports == original"),
    ("tests/test_datasets.py::test_split_by_class_counts_is_the_first_original_definition", "full",
     "synthetic labels: port == FIRST original splitTrainTestSet (data_loader.py line 49), all outputs"),
    ("tests/test_datasets.py::test_real_cubes_and_patches_match_original_data_loader", "full",
     "Trento and Augsburg real data: entire padded HSI and radar cubes == original minmax_normalize + "
     "addZeroPadding; ALL labelled-pixel patches (30,214 / 78,294) == original createImgCubeGenerator"),
    ("tests/test_datasets.py::test_berlin_cube_values_match_formula", "spot",
     "Berlin real data: 2,000 random pixels x all 244 bands == released formula with global numpy min/max "
     "(full-cube original comparison not run: memory)"),
    ("tests/test_datasets.py::test_evaluation_patches_match_original_mainqmf_extraction", "spot",
     "Trento real data: first and last 300 of 30,214 labelled pixels == original main_test.mainqmf extraction "
     "(float64 padding, np.where order, FloatTensor transpose)"),
    ("tests/test_augmentation.py::test_A_batching_does_not_change_original_sequence", "full",
     "synthetic 97 pixels x 3 variants, seeds 430/431/439/[430,1]: original data_aug_single_batch output identical "
     "for batch sizes 1/7/50/64/97"),
    ("tests/test_augmentation.py::test_B_lazy_equals_materialised_sequential", "full",
     "synthetic: lazy regeneration == one materialised sequential pass (HSI, radar, labels; dtype/shape/values)"),
    ("tests/test_augmentation.py::test_C_lazy_equals_original_data_aug_single_batch", "full",
     "synthetic: lazy regeneration == ORIGINAL data_aug_single_batch after the same np.random.seed"),
    ("tests/test_augmentation.py::test_D_random_access_order", "full",
     "synthetic: random access order gives identical samples; cached k == regenerated k"),
    ("tests/test_augmentation.py::test_D_dataset_item_access_order_independent", "full",
     "synthetic, through the Dataset class: items independent of access order and == materialised pass"),
    ("tests/test_augmentation.py::test_E_released_diagnostic_index_pipeline_equals_original", "full",
     "synthetic: diagnostic index pipeline == original functions on materialised arrays (train/val/test)"),
    ("tests/test_augmentation.py::test_real_patches_lazy_equals_original", "spot",
     "real data, all three datasets, train and validation streams: first 40 pixels (120 samples) of each stream "
     "== original data_aug_single_batch with the same seed"),
    ("tests/test_datasets.py::test_clean_split_counts_shapes_and_items", "full",
     "per-class pixel and sample counts of train/val/test == approved spec; item shapes/dtypes checked on 3 items "
     "per set"),
    ("tests/test_datasets.py::test_clean_no_pixel_leakage", "full",
     "all samples: train/val/test source-pixel sets pairwise disjoint; exactly 3 variants per train/val pixel; "
     "test one un-augmented sample per pixel"),
    ("tests/test_datasets.py::test_clean_split_is_pixel_level_row_major_and_deterministic", "full",
     "split re-derived independently from the fixed training mask == dataset split (all pixels); stream RNG states "
     "re-derived from the seeds (first 50 per stream, spot)"),
    ("tests/test_datasets.py::test_full_rebuild_is_identical", "spot",
     "Trento and Augsburg rebuilt from scratch: entire cubes identical; 60 evenly spaced items per set identical"),
    ("tests/test_datasets.py::test_released_diagnostic_matches_original_chain", "full",
     "Trento diagnostic: sizes, class counts and the ENTIRE index chain == original first splitTrainTestSet + "
     "stratified 20 % validation split on the real labels"),
    ("tests/test_datasets.py::test_released_diagnostic_augmentation_matches_original", "spot",
     "Trento diagnostic stream: first 40 of 30,214 pixels == original data_aug_single_batch with seed 430"),
    ("tests/test_datasets.py::test_clean_and_diagnostic_are_separate", "full",
     "clean and diagnostic bundles are separate objects/streams with their own sizes and protocol tags"),
]

LIMITATIONS = [
    {"id": "trento_precision",
     "text": "Trento HSI/LiDAR files available here are float32, so the released min-max formula runs in float32. "
             "If the authors' (unavailable) Baidu HSI.mat/LiDAR.mat were float64, their normalised values would "
             "differ by up to ~1e-7 relative. Cannot be verified without the authors' files."},
    {"id": "authors_input_files",
     "text": "The authors' Baidu-hosted HSI.mat/LiDAR.mat/gt.mat cannot be byte-compared. Counts, band numbers and "
             "dimensions match the paper tables and the band counts hard-coded in main_test.py."},
    {"id": "augsburg_berlin_original_pipeline",
     "text": "The released code contains no Augsburg or Berlin data pipeline (data_loader.py is Trento-only; the "
             "released cache approach would need ~165 GB of patches for Berlin). How the authors produced their "
             "Augsburg and Berlin results cannot be determined."},
    {"id": "unrecoverable_augmentation_draws",
     "text": "The released data_loader.py never seeds np.random; the authors' augmentation draws are unrecoverable. "
             "aug_seed = 430 is a deterministic reconstruction of the cache-once workflow (one realisation shared "
             "by all runs). Agreement with the paper can only be statistical."},
    {"id": "trento_split_source",
     "text": "The fixed Trento split is recovered from MFT patch files (exact full-patch matches, audit H.1); it "
             "equals the split MFT used, which the paper cites, but is not taken from an authors' file."},
    {"id": "berlin_parity_scope",
     "text": "Berlin normalisation parity is a spot check (2,000 pixels x all bands) plus the element-wise argument "
             "and synthetic chunking tests; a full original-function comparison was not run for memory reasons."},
    {"id": "spot_checks",
     "text": "Checks marked 'spot' compare the stated subsets only; see parity_and_verification."},
]


def fingerprint(bundle):
    h = hashlib.sha256()
    sets = {"train": bundle.train, "val": bundle.val}
    if bundle.test is not None:
        sets["test"] = bundle.test
    sets.update(bundle.extra)
    for name, ds in sets.items():
        h.update(name.encode())
        h.update(np.ascontiguousarray(ds.source_pixels()).tobytes())
        h.update(np.ascontiguousarray(np.asarray(ds.labels, np.int64)).tobytes())
        if hasattr(ds, "stream"):
            h.update(ds.stream.k.tobytes())
            for st in ds.stream.states[:: max(1, len(ds.stream.states) // 50)]:
                h.update(st[1].tobytes())
        for j in np.linspace(0, len(ds) - 1, 60).astype(int):
            hs, ss, y = ds.sample_arrays(int(j))
            h.update(hs.tobytes()); h.update(ss.tobytes()); h.update(str(y).encode())
    return h.hexdigest()


def _sets(b):
    s = {"train": b.train, "val": b.val}
    if b.test is not None:
        s["test"] = b.test
    s.update(b.extra)
    return s


def dataset_entry(cfg_name):
    cfg = load_config(os.path.join(ROOT, "configs", cfg_name + ".yaml"))
    d = cfg["dataset"]
    b = build_datasets(cfg, log=lambda *a: None)
    fp1 = fingerprint(b)
    i = b.info
    sets = _sets(b)
    px = {k: set(map(tuple, v.source_pixels().tolist())) for k, v in sets.items()}
    item = b.train[0]
    prov = dict(i.get("split_provenance", {}))
    prov.pop("cache", None)                                  # run-dependent (created vs loaded)
    e = {
        "dataset": d["name"], "protocol": i["protocol"], "class_names": d["class_names"],
        "num_classes": d["num_classes"], "patch_size": d["patch_size"],
        "raw_shapes": i["raw_shapes"], "raw_dtypes": i["raw_dtypes"],
        "normalized_dtypes": {m: i["preprocessing"][m]["normalized_dtype"] for m in ("hsi", "radar")},
        "padded_cube_shapes_hwc_float32": i["padded_shapes"], "patch_shapes_chw": i["patch_shapes_chw"],
        "item_spec": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in item.items()},
        "sample_counts": i["sizes"], "distinct_source_pixels": i["source_pixels"],
        "class_counts_samples": i["class_counts"],
        "label_range": {k: [int(np.min(v.labels)), int(np.max(v.labels))] for k, v in sets.items()},
        "augmentation": {"copies": d["augmentation"]["copies"], "noise_std": d["augmentation"]["noise_std"],
                         "aug_seed": d["augmentation"]["aug_seed"], "streams": i["augmentation_seeds"],
                         "variants": ["original", "flip(axis=1) of patch + N(0, 0.02)", "rot90(k), k=randint(4)"],
                         "applied_to": ("train and validation subsets separately; test never"
                                        if b.test is not None else "all labelled pixels before the split "
                                        "(released-code order)")},
        "validation_split": {"ratio": d["val_ratio"], "random_state": d["val_random_state"],
                             "level": "pixel, before augmentation" if b.test is not None
                             else "augmented samples (released code)"},
        "preprocessing": i["preprocessing"],
        "cubes_finite": bool(np.isfinite(b.cubes.hsi).all() and np.isfinite(b.cubes.radar).all()),
        "mask_sha256": {"train": i["train_mask_sha256"], "test": i["test_mask_sha256"]},
        "split_source": i["split_source"],
    }
    if prov:
        e["split_provenance"] = prov
    if b.test is not None:
        e["overlap_source_pixels"] = {"train_val": len(px["train"] & px["val"]),
                                      "train_test": len(px["train"] & px["test"]),
                                      "val_test": len(px["val"] & px["test"])}
    else:
        diag = dict(i["diagnostic"])
        e["intentional_leakage"] = {
            "statement": ("INTENTIONAL: reproduces the released code's augment-then-split protocol, in which "
                          "augmented copies of the same pixel fall on both sides of the train/test split. "
                          "Diagnostic only; never a headline result."),
            **diag,
            "overlap_source_pixels": {"train_val": len(px["train"] & px["val"]),
                                      "train_released_test": len(px["train"] & px["released_test"]),
                                      "val_released_test": len(px["val"] & px["released_test"]),
                                      "train_or_val_and_fixed_test": len((px["train"] | px["val"]) & px["test_fixed"])}}
        e["preprocessing"]["fixed_test_pixels_inside_fixed_training_windows"]["note"] = (
            "computed from the FIXED Table-4 split; it does NOT describe this diagnostic's own (released-protocol) "
            "training samples, whose leakage is reported under intentional_leakage")
    del b; gc.collect()
    b2 = build_datasets(cfg, log=lambda *a: None)
    fp2 = fingerprint(b2)
    del b2; gc.collect()
    e["determinism"] = {"sha256_fingerprint": fp1, "rebuild_identical": fp1 == fp2}
    return e


class _Collector:
    def __init__(self):
        self.res = {}

    def pytest_runtest_logreport(self, report):
        base = report.nodeid.split("[")[0]
        if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
            r = self.res.setdefault(base, {"passed": 0, "failed": 0, "skipped": 0})
            r[report.outcome] += 1


def run_checks():
    import pytest
    col = _Collector()
    ids = [os.path.join(ROOT, c[0].replace("/", os.sep)) for c in CHECKS]
    pytest.main(ids + ["-q", "-p", "no:cacheprovider", "-W", "ignore::RuntimeWarning", "--rootdir", ROOT], plugins=[col])
    out = []
    for nodeid, scope, desc in CHECKS:
        r = next((v for k, v in col.res.items() if k.replace(os.sep, "/").endswith(nodeid)), None)
        r = r or {"passed": 0, "failed": 0, "skipped": 0}
        status = "passed" if r["passed"] and not r["failed"] and not r["skipped"] else \
            ("failed" if r["failed"] else "skipped")
        out.append({"check": nodeid, "scope": scope, "description": desc, "status": status,
                    "parametrised_cases": r})
    return out


def build_report():
    rep = {"report_version": REPORT_VERSION, "generated_by": "scripts/inspect_datasets.py",
           "specification": "docs/PHASE3A_DATASET_SPEC.md",
           "clean_fixed_split_protocol": {n: dataset_entry(n) for n in CLEAN},
           "released_code_diagnostic": {"trento": dataset_entry(DIAG)}}
    rep["parity_and_verification"] = run_checks()
    rep["unresolved_discrepancies_and_limitations"] = LIMITATIONS
    ok = all(c["status"] == "passed" for c in rep["parity_and_verification"])
    for e in list(rep["clean_fixed_split_protocol"].values()) + [rep["released_code_diagnostic"]["trento"]]:
        ok &= e["determinism"]["rebuild_identical"] and e["cubes_finite"]
    for e in rep["clean_fixed_split_protocol"].values():
        ok &= not any(e["overlap_source_pixels"].values())
    rep["all_checks_passed"] = bool(ok)
    return rep


def summarise(rep):
    for n, e in list(rep["clean_fixed_split_protocol"].items()) + [("trento (diagnostic)",
                                                                   rep["released_code_diagnostic"]["trento"])]:
        f = e["preprocessing"]["fixed_test_pixels_inside_fixed_training_windows"]
        print(f"{n:20s} samples {e['sample_counts']} | overlap "
              f"{e.get('overlap_source_pixels', e.get('intentional_leakage', {}).get('overlap_source_pixels'))} | "
              f"fixed-split test px inside fixed-split training windows {f['count']}/{f['of']} ({f['percent']:.2f}%) | "
              f"rebuild identical {e['determinism']['rebuild_identical']}")
    for c in rep["parity_and_verification"]:
        print(f"  [{c['status']:7s}] [{c['scope']}] {c['check'].split('::')[1]} {c['parametrised_cases']}")
    print("ALL CHECKS PASSED" if rep["all_checks_passed"] else "SOME CHECKS FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rep = build_report()
    summarise(rep)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rep, f, indent=2, sort_keys=True)
            f.write("\n")
    sys.exit(0 if rep["all_checks_passed"] else 1)


if __name__ == "__main__":
    main()
