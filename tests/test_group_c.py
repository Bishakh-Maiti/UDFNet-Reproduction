"""Group C (standalone `group_c.py`; docs/PHASE4C_EXECUTION_PLAN.md Sec. 16) and Group A/B preservation.

Group C = Group A diagnostic data pipeline + Group B training (exactly 500 epochs, constant LR 1e-4, no scheduler,
no early stopping, final-epoch checkpoint evaluated, no model_best.pt), in its own tree, manifest and results.
It must be strictly additive: Group A/B configs, hashes, campaign definitions and behaviour unchanged.
"""
import csv
import json
import os
import sys

import numpy as np
import pytest
import torch

from datasets.augmentation import AugmentationStream
from datasets.base import AugmentedPatchDataset, PixelPatchDataset, SceneCubes
from datasets.dataset_registry import DatasetBundle
from models import UDFNet
from tests.conftest import requires_cuda
from tests.data_fixtures import bundle_for, requires_data
from tests.test_training import DictSet
from training import experiment as EXP
from training.trainer import train_from_scratch
from utils.config import REPO_ROOT

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import group_c as GC  # noqa: E402
import run_campaign as RC  # noqa: E402   (importable: group_c puts scripts/ on sys.path)
import validate_results as VR  # noqa: E402

FROZEN = {   # Group A (Phase 4C pre-flight) and Group B (pre-flight on 20fd3a2): must never change
    "trento_clean": "39c27a76bd4da2b8aae43af3635d5d76165f5e83c8d32b3b486ef0af8acf23e0",
    "augsburg_clean": "1da1feb0f06f88f775f5a21190c1fb991926c1bdb1ea4431dc0c0b5924290a7e",
    "berlin_clean": "fc9f7d1a9e8f6d71d2aa76df0f7b41706055a7de499645e845115e5324ed8f35",
    "trento_diagnostic": "21b8266f5bf49a4fb7eba9453660342a6ca995b0726aaaaea1b3072e2e8931fa",
    "trento_500ep": "401705f2f86bd5790d418913df3928e26aa43a362eb41457fbb060bf1b226237",
}
GROUPS_A_B = {"trento_clean": "configs/trento.yaml", "augsburg_clean": "configs/augsburg.yaml",
              "berlin_clean": "configs/berlin.yaml", "trento_diagnostic": "configs/trento_repo_protocol.yaml",
              "trento_500ep": "configs/secondary/trento_500ep.yaml"}


# ------------------------------------------------------------------ Group A / B preservation
@pytest.mark.parametrize("name", list(FROZEN))
def test_group_a_and_b_config_hashes_unchanged(name):
    assert EXP.config_hash(RC.load_group_config(name)) == FROZEN[name]


def test_campaign_definitions_unchanged_and_group_c_not_registered():
    assert {n: g["config"] for n, g in RC.GROUPS.items()} == GROUPS_A_B
    assert GC.NAME not in RC.GROUPS
    assert RC.EXPECTED_PROTOCOL == {"clean": "fixed_split", "diagnostic": "released_code_intended",
                                    "secondary": "fixed_split"}
    assert RC.EVAL_SETS == {"clean": ["test"], "diagnostic": ["test_fixed", "eval_all_labelled"],
                            "secondary": ["test"]}


def test_group_c_writes_only_its_own_tree_and_results():
    cfg = GC.load_cfg()
    root = GC.tree_root(cfg)
    assert os.path.normpath(root) == os.path.normpath(os.path.join(REPO_ROOT, "experiments/secondary_diagnostic_500ep"))
    assert os.path.normpath(GC.manifest_path(root)) != os.path.normpath(
        os.path.join(REPO_ROOT, "experiments", RC.MANIFEST_NAME))           # never the Group A/B manifest
    for p in (GC.SUMMARY, GC.VALIDATION, GC.REPORT):
        assert os.path.normpath(os.path.dirname(p)) == os.path.normpath(
            os.path.join(REPO_ROOT, "results", "secondary_diagnostic_500ep"))
    d_c = os.path.normpath(GC.run_dir_c(cfg, 430))
    assert d_c == os.path.normpath(os.path.join(root, "trento", "released_code_intended", "seed_430"))
    ex = os.path.join(REPO_ROOT, "experiments")
    for n in RC.GROUPS:          # disjoint from every Group A/B subtree
        other = os.path.normpath(os.path.dirname(RC.group_run_dir(RC.load_group_config(n), 430, ex))) + os.sep
        mine = os.path.normpath(root) + os.sep
        assert not (other.startswith(mine) or mine.startswith(other)), n


# ------------------------------------------------------------------ configuration
def test_group_c_config_is_the_diagnostic_plus_exactly_the_group_b_overrides():
    cfg = GC.load_cfg()
    diff = GC.config_differences(cfg, GC.load_cfg(GC.A_DIAG["config"]))
    assert diff == {"experiment.output_root": ("experiments", "experiments/secondary_diagnostic_500ep"),
                    "train.early_stop_patience": (20, None),
                    "train.lr_scheduler.type": ("reduce_on_plateau", "none"),
                    "train.checkpoint_selection": ("<absent>", "final_epoch")}
    assert GC.conformance_problems(cfg) == []
    # the Group C training overrides are exactly Group B's
    b_diff = GC.config_differences(RC.load_group_config("trento_500ep"), RC.load_group_config("trento_clean"))
    assert {k: v[1] for k, v in b_diff.items() if k != "experiment.output_root"} == \
        {k: v[1] for k, v in diff.items() if k != "experiment.output_root"}
    assert cfg["experiment"]["protocol"] == "released_code_intended" and cfg["train"]["max_epochs"] == 500
    assert cfg["train"]["lr"] == 1e-4 and list(cfg["experiment"]["seeds"]) == GC.SEEDS == list(range(430, 440))
    assert EXP.config_hash(cfg) not in FROZEN.values()


def test_seeds_outside_430_439_are_rejected():
    with pytest.raises(SystemExit):
        GC.main(["run", "--seeds", "429"])


# ------------------------------------------------------------------ data pipeline (real Trento data)
@requires_data("trento")
def test_group_c_data_pipeline_is_identical_to_group_a_diagnostic():
    from datasets import build_datasets
    c = build_datasets(GC.load_cfg(), log=lambda *a: None)
    a = bundle_for("trento", "trento_repo_protocol")
    assert c.protocol == a.protocol == "released_code_intended" and c.test is None and a.test is None
    for x, y in ((c.train, a.train), (c.val, a.val), (c.extra["released_test"], a.extra["released_test"])):
        for k in ("coords", "pixel_labels", "pixel_of", "variant_of"):
            assert np.array_equal(getattr(x, k), getattr(y, k)), k
        for j in np.linspace(0, len(x) - 1, 40).astype(int):        # identical tensors (augmentation included)
            sx, sy = x[int(j)], y[int(j)]
            assert all(torch.equal(sx[k], sy[k]) for k in sx), j
    for k in ("test_fixed", "eval_all_labelled"):
        assert np.array_equal(c.extra[k].coords, a.extra[k].coords)
        assert np.array_equal(c.extra[k].pixel_labels, a.extra[k].pixel_labels)
    # sample and pixel counts (dataset report, released_code_diagnostic)
    assert (len(c.train), len(c.val), len(c.extra["released_test"])) == (1965, 492, 88185)
    assert (len(c.extra["test_fixed"]), len(c.extra["eval_all_labelled"])) == (29395, 30214)
    trv = set(c.train.pixel_of.tolist()) | set(c.val.pixel_of.tolist())
    assert len(set(c.train.pixel_of.tolist())) == 1894 and len(set(c.val.pixel_of.tolist())) == 486 and len(trv) == 2356
    test_px = {tuple(p) for p in c.extra["test_fixed"].coords.tolist()}
    assert sum(tuple(c.train.coords[p]) in test_px for p in trv) == 2239         # intentional leakage (inherited)
    # the evaluated population equals Group B's (clean-split) test set
    clean = bundle_for("trento")
    assert np.array_equal(c.extra["test_fixed"].coords, clean.test.coords)
    assert np.array_equal(c.extra["test_fixed"].pixel_labels, clean.test.pixel_labels)


# ------------------------------------------------------------------ training behaviour (synthetic data)
def tcfg(name_or_path, **kw):
    cfg = GC.load_cfg(name_or_path)
    t = dict(cfg["train"])
    t.update(num_workers=0, **kw)
    return t


@requires_cuda
def test_group_c_training_config_runs_exactly_500_epochs_at_constant_lr(tmp_path):
    L, R, K = 6, 2, 3
    t = tcfg(GC.CONFIG)
    assert t["max_epochs"] == 500
    out = train_from_scratch(432, DictSet(64, L, R, K, 5), DictSet(16, L, R, K, 6),
                             lambda: UDFNet(L, R, num_classes=K), t, "cuda", str(tmp_path))
    res, log = out.result, out.result["epoch_log"]
    assert res["epochs_run"] == 500 == len(log) and res["stop_reason"] == "max_epochs"
    assert out.scheduler is None and res["lr_reductions"] == 0 and all(r["lr"] == 1e-4 for r in log)
    assert res["initial_lr"] == res["final_lr"] == 1e-4 == out.optimizer.param_groups[0]["lr"]
    assert max(r["n_no_improve"] for r in log) >= 20            # released early stopping WOULD have fired
    assert res["group_b_options"] == {"checkpoint_selection": "final_epoch", "lr_scheduler": "none",
                                      "early_stopping": "disabled", "evaluated_epoch": 500}
    assert not os.path.exists(tmp_path / "model_best.pt")
    ck = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ck["epoch"] == 500 and ck["scheduler"] is None
    assert all(torch.equal(ck["state_dict"][k].cpu(), v.cpu()) for k, v in out.model.state_dict().items())


@requires_cuda
def test_group_c_first_epochs_reproduce_group_a_diagnostic_logs_and_weights(tmp_path):
    """Plan Sec. 13.4 applied to C: with the ACTUAL Group A diagnostic and Group C training sections, Group C's
    first E_A epochs reproduce the diagnostic's log and weights bit-for-bit."""
    L, R, K = 6, 2, 3
    tr, va = DictSet(128, L, R, K, 7), DictSet(32, L, R, K, 8)
    mk = lambda: UDFNet(L, R, num_classes=K)  # noqa: E731
    a = train_from_scratch(433, tr, va, mk, tcfg(GC.A_DIAG["config"], max_epochs=60), "cuda", str(tmp_path / "a"))
    e_a = a.result["epochs_run"]
    assert a.result["stop_reason"] == "early_stop" and os.path.exists(tmp_path / "a" / "model_best.pt")
    c = train_from_scratch(433, tr, va, mk, tcfg(GC.CONFIG, max_epochs=e_a + 5), "cuda", str(tmp_path / "c"))
    la, lc = (list(csv.DictReader(open(tmp_path / x / "train_log.csv"))) for x in ("a", "c"))
    ok, n = VR.ab_logs_consistent(la, lc)
    assert ok and n == e_a and len(lc) == e_a + 5
    c2 = train_from_scratch(433, tr, va, mk, tcfg(GC.CONFIG, max_epochs=e_a), "cuda", str(tmp_path / "c2"))
    wa = torch.load(tmp_path / "a" / "checkpoint.pt", map_location="cpu", weights_only=True)["state_dict"]
    assert all(torch.equal(wa[k], v.cpu()) for k, v in c2.model.state_dict().items())


# ------------------------------------------------------------------ campaign behaviour (toy diagnostic bundle)
K_TOY, L_TOY, R_TOY = 3, 6, 2


def toy_diag_bundle():
    """Diagnostic-shaped bundle (no 'test'; evaluation sets 'test_fixed' and 'eval_all_labelled')."""
    g = np.random.default_rng(0)
    cubes = SceneCubes(g.random((40, 40, L_TOY)).astype(np.float32), g.random((40, 40, R_TOY)).astype(np.float32), 11)
    pix = np.array([(r, c) for r in range(30) for c in range(30)])
    lab = (np.arange(len(pix)) % K_TOY) + 1
    tr, va = pix[:150], pix[150:200]
    mk = lambda c, y, s: AugmentedPatchDataset.all_variants(  # noqa: E731
        cubes, c, y, AugmentationStream(s, len(c), (11, 11, L_TOY), (11, 11, R_TOY)))
    extra = {"test_fixed": PixelPatchDataset(cubes, pix[200:500], lab[200:500]),
             "eval_all_labelled": PixelPatchDataset(cubes, pix[:500], lab[:500])}
    b = DatasetBundle("toy", "released_code_intended", cubes, mk(tr, lab[:150], 430), mk(va, lab[150:200], [430, 1]),
                      None, extra)
    b.info = {"preprocessing": {}, "test_mask_sha256": "toy", "sizes": {}}
    return b


def toy_c_cfg(max_epochs=3):
    t = tcfg(GC.CONFIG, max_epochs=max_epochs)
    test_counts = [100, 100, 100]                  # pixels 200..499, labels cycle 1..3
    return {"experiment": {"name": "toy", "protocol": "released_code_intended", "output_root": "unused",
                           "seeds": GC.SEEDS},
            "dataset": {"name": "toy", "hsi_bands": L_TOY, "radar_bands": R_TOY, "num_classes": K_TOY,
                        "class_names": ["c1", "c2", "c3"],
                        "expected_test_counts": test_counts, "expected_train_counts": [67, 67, 66],
                        "augmentation": {"copies": 3, "noise_std": 0.02, "aug_seed": 430}, "paths": {}},
            "model": {"hidden_size": 128, "num_parallel": 2, "num_reslayer": 2, "bn_threshold": 0.02},
            "train": t, "eval": {"batch_size": 200}}


@requires_cuda
def test_run_block_runs_checks_skips_restarts_and_never_overwrites(tmp_path):
    cfg, b = toy_c_cfg(), toy_diag_bundle()
    root = str(tmp_path / "C")
    manifest = {"config_hash": EXP.config_hash(cfg)}
    logs = []
    GC.run_block_c([430, 431], cfg, root, manifest, build=lambda c: b, log=logs.append)
    for s in (430, 431):
        d = GC.run_dir_c(cfg, s, root)
        assert d.startswith(root) and os.path.isfile(os.path.join(d, "metrics.json"))
        assert not os.path.exists(os.path.join(d, "model_best.pt"))
        assert GC.check_run_c(d, cfg, manifest["config_hash"], s) == []
        m = json.load(open(os.path.join(d, "metrics.json")))
        assert set(m["evaluation"]) == {"test_fixed", "eval_all_labelled"} and m["training"]["epochs_run"] == 3
    assert sum(x.startswith("[check]") for x in logs) == 2
    # completed runs are skipped
    logs.clear()
    GC.run_block_c([430, 431], cfg, root, manifest, build=lambda c: b, log=logs.append)
    assert "to run []" in logs[0] and sum(x.startswith("[skip]") for x in logs) == 2
    # an interrupted run restarts from scratch (partial kept as .failed-1)
    d432 = GC.run_dir_c(cfg, 432, root)
    os.makedirs(d432 + ".partial")
    GC.run_block_c([432], cfg, root, manifest, build=lambda c: b, log=logs.append)
    assert os.path.isdir(d432 + ".partial.failed-1") and os.path.isfile(os.path.join(d432, "metrics.json"))
    # a completed run with another hash is never overwritten
    m = json.load(open(os.path.join(d432, "metrics.json")))
    m["config_hash"] = "x" * 64
    json.dump(m, open(os.path.join(d432, "metrics.json"), "w"))
    with pytest.raises(GC.Halt, match="refusing to overwrite"):
        GC.run_block_c([432], cfg, root, manifest, build=lambda c: b, log=logs.append)
    # an unfrozen or changed hash halts before anything runs
    with pytest.raises(GC.Halt, match="not frozen"):
        GC.run_block_c([433], cfg, root, {}, build=lambda c: b, log=logs.append)
    with pytest.raises(GC.Halt, match="frozen"):
        GC.run_block_c([433], cfg, root, {"config_hash": "y" * 64}, build=lambda c: b, log=logs.append)
    assert not os.path.exists(GC.run_dir_c(cfg, 433, root))


@requires_cuda
@pytest.mark.parametrize("bad", ["epochs", "lr", "options", "best", "coverage"])
def test_check_run_c_detects_violations(tmp_path, bad):
    cfg, b = toy_c_cfg(), toy_diag_bundle()
    root = str(tmp_path / "C")
    h = EXP.config_hash(cfg)
    GC.run_block_c([430], cfg, root, {"config_hash": h}, build=lambda c: b, log=lambda *a: None)
    d = GC.run_dir_c(cfg, 430, root)
    mp = os.path.join(d, "metrics.json")
    m = json.load(open(mp))
    if bad == "epochs":
        m["training"]["epochs_run"] = 2
    elif bad == "lr":
        m["training"]["final_lr"] = 3e-5
    elif bad == "options":
        m["training"]["group_b_options"]["checkpoint_selection"] = "best_val"
    elif bad == "best":
        open(os.path.join(d, "model_best.pt"), "w").close()
    else:
        cfg = dict(cfg, dataset=dict(cfg["dataset"], expected_test_counts=[101, 100, 99]))
    json.dump(m, open(mp, "w"))
    assert GC.check_run_c(d, cfg, h, 430), bad


@requires_cuda
def test_failed_check_quarantines_the_new_run_and_halts(tmp_path, monkeypatch):
    cfg, b = toy_c_cfg(), toy_diag_bundle()
    root = str(tmp_path / "C")
    monkeypatch.setattr(GC, "check_run_c", lambda *a: ["synthetic failure"])
    with pytest.raises(GC.Halt, match="synthetic failure"):
        GC.run_block_c([430], cfg, root, {"config_hash": EXP.config_hash(cfg)}, build=lambda c: b,
                       log=lambda *a: None)
    d = GC.run_dir_c(cfg, 430, root)
    assert not os.path.exists(d) and os.path.isfile(os.path.join(d + ".invalid-1", "metrics.json"))


@requires_cuda
def test_all_ten_seeds_summarised_separately(tmp_path):
    cfg, b = toy_c_cfg(max_epochs=2), toy_diag_bundle()
    root = str(tmp_path / "C")
    h = EXP.config_hash(cfg)
    GC.run_block_c(GC.SEEDS, cfg, root, {"config_hash": h}, build=lambda c: b, log=lambda *a: None)
    S = GC.summarise_c(cfg, root, h)
    assert S["seeds"] == list(range(430, 440)) and S["complete"] and not S["headline"]
    assert S["kind"] == "secondary_diagnostic" and S["headline_set"] == "test_fixed"
    assert set(S["evaluation"]) == {"test_fixed", "eval_all_labelled"}
    assert S["evaluation"]["test_fixed"]["n_pixels"] == 300 and S["evaluation"]["test_fixed"]["OA"]["n"] == 10
    assert S["training"]["all_runs_completed_exactly_max_epochs"] and S["training"]["lr_reductions_total"] == 0
    assert S["final_epoch_log"]["lr"]["mean"] == 1e-4
    with pytest.raises(GC.Halt, match="missing seeds"):
        GC.summarise_c(cfg, str(tmp_path / "empty"), h)


def test_report_generator_runs_on_synthetic_group_c_summary(tmp_path):
    """The report reads the committed A/B summaries (read-only) and a Group C summary; here a synthetic one derived
    from the Group A diagnostic summary. It writes only to tmp_path."""
    import copy as _copy
    before = {p: open(os.path.join(REPO_ROOT, "results", p), "rb").read() for p in
              ("trento_summary.json", "trento_released_code_diagnostic_summary.json",
               "secondary_500ep/trento_summary.json")}
    D = json.load(open(os.path.join(REPO_ROOT, "results", "trento_released_code_diagnostic_summary.json")))
    C = _copy.deepcopy(D)
    C.update(config_hash="0" * 64, group=GC.NAME)
    json.dump(C, open(tmp_path / "c.json", "w"))
    json.dump({"checks": [{"check": "inventory", "passed": True}]}, open(tmp_path / "v.json", "w"))
    out = tmp_path / "report.md"
    GC.write_report(str(out), str(tmp_path / "c.json"), validation=str(tmp_path / "v.json"))
    text = out.read_text(encoding="utf-8")
    assert "Main question: Group B vs. Group C" in text and "29,395" in text and "2,239" in text
    assert "does not show how the paper's numbers were produced" in text
    assert before == {p: open(os.path.join(REPO_ROOT, "results", p), "rb").read() for p in before}


@requires_data("trento")
def test_validate_on_real_config_without_runs_reports_missing_and_checks_masks():
    rep = GC.validate_c(GC.load_cfg(), root=os.path.join(REPO_ROOT, "experiments", "_does_not_exist_group_c"))
    checks = {c["check"]: c["passed"] for c in rep["checks"]}
    assert checks == {"inventory": False, "mask_identity": True} and not rep["all_passed"]
