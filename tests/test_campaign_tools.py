"""Phase 4C campaign tools on SYNTHETIC run directories: halt conditions, independent metrics, aggregation maths and
refusals, clean/diagnostic separation, comparison table, never-overwrite rule and config conformance."""
import json
import os
import sys

import numpy as np
import pytest
import yaml

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import aggregate_runs as AGG  # noqa: E402
import compare_to_paper as CMP  # noqa: E402
import preflight as PF  # noqa: E402
import run_campaign as RC  # noqa: E402
from training.experiment import config_hash, run_dir  # noqa: E402
from utils.metrics import classification_metrics  # noqa: E402


# ------------------------------------------------------------------ helpers
def fake_run(root, group, seed, oa_shift=0.0, hash_override=None, protocol_override=None, rng=None):
    """A complete synthetic run directory whose metrics.json is consistent with its predictions."""
    cfg = RC.load_group_config(group)
    kind = RC.GROUPS[group]["kind"]
    d = RC.group_run_dir(cfg, seed, str(root))       # group-specific tree (Group B -> <root>/secondary_500ep/...)
    os.makedirs(d, exist_ok=True)
    K = int(cfg["dataset"]["num_classes"])
    rng = rng or np.random.default_rng(seed)
    evaluation = {}
    for s in RC.EVAL_SETS[kind]:
        counts = RC.expected_eval_counts(cfg, s)
        y = np.repeat(np.arange(1, K + 1), counts)
        p = np.where(rng.random(len(y)) < 0.9 + oa_shift, y, rng.integers(1, K + 1, len(y)))
        coords = np.stack([np.arange(len(y)) // 1000, np.arange(len(y)) % 1000], 1)
        np.savez_compressed(os.path.join(d, f"predictions_{s}.npz"), coords=coords, y_true=y, y_pred=p,
                            y_pred_hsi=p, y_pred_radar=p)
        m = classification_metrics(y, p, K)
        m["hsi_only"] = m["radar_only"] = {"OA": m["OA"]}
        evaluation[s] = m
    for f in ("config_resolved.yaml", "train_log.csv", "checkpoint.pt", "model_best.pt"):
        open(os.path.join(d, f), "w").close()
    metrics = {"dataset": cfg["dataset"]["name"], "protocol": protocol_override or cfg["experiment"]["protocol"],
               "seed": seed, "config_hash": hash_override or config_hash(cfg), "evaluation": evaluation,
               "training": {"epochs_run": 50, "best_epoch": 30, "best_val_fused_acc": 0.99, "stop_reason": "early_stop",
                            "lr_reductions": 0, "n_nonfinite_batch_losses_total": 1},
               "timing_seconds": {"train": 100.0, "evaluation": 10.0}}
    json.dump(metrics, open(os.path.join(d, "metrics.json"), "w"))
    return cfg, d, metrics


# ------------------------------------------------------------------ independent metrics
@pytest.mark.parametrize("K", [6, 7, 8])
def test_independent_metrics_equal_reporting_metrics(K):
    g = np.random.default_rng(K)
    y = np.concatenate([np.arange(1, K + 1), g.integers(1, K + 1, 3000)])
    p = np.where(g.random(len(y)) < 0.8, y, g.integers(1, K + 1, len(y)))
    a, b = RC.independent_metrics(y, p, K), classification_metrics(y, p, K)
    assert a["confusion_matrix"] == b["confusion_matrix"]
    assert all(abs(a[k] - b[k]) < 1e-12 for k in ("OA", "AA", "Kappa"))


# ------------------------------------------------------------------ halt conditions
@pytest.mark.parametrize("group", ["trento_clean", "trento_diagnostic"])
def test_check_run_accepts_a_valid_run(tmp_path, group):
    cfg, d, _ = fake_run(tmp_path, group, 430)
    assert RC.check_run(d, cfg, config_hash(cfg), 430, RC.GROUPS[group]["kind"]) == []


@pytest.mark.parametrize("mutation", ["lr", "nonfinite", "hash", "stop", "coverage", "metrics", "artifact", "seed"])
def test_check_run_detects_every_halt_condition(tmp_path, mutation):
    cfg, d, m = fake_run(tmp_path, "trento_clean", 430)
    mp = os.path.join(d, "metrics.json")
    if mutation == "lr":
        m["training"]["lr_reductions"] = 1
    elif mutation == "nonfinite":
        m["training"]["n_nonfinite_batch_losses_total"] = 2
    elif mutation == "hash":
        m["config_hash"] = "0" * 64
    elif mutation == "stop":
        m["training"]["stop_reason"] = "crashed"
    elif mutation == "seed":
        m["seed"] = 431
    elif mutation == "metrics":
        m["evaluation"]["test"]["OA"] += 1e-6
    elif mutation == "coverage":
        z = dict(np.load(os.path.join(d, "predictions_test.npz")))
        np.savez_compressed(os.path.join(d, "predictions_test.npz"), **{k: v[:-1] for k, v in z.items()})
    elif mutation == "artifact":
        os.remove(os.path.join(d, "model_best.pt"))
    json.dump(m, open(mp, "w"))
    assert RC.check_run(d, cfg, config_hash(cfg), 430, "clean"), mutation


# ------------------------------------------------------------------ aggregation
def test_aggregation_maths_and_completeness(tmp_path):
    cfg = RC.load_group_config("trento_clean")
    h = config_hash(cfg)
    oas = []
    for i, s in enumerate(RC.SEEDS):
        _, _, m = fake_run(tmp_path, "trento_clean", s, oa_shift=0.005 * i)
        oas.append(100 * m["evaluation"]["test"]["OA"])
    S = AGG.summarise("trento_clean", str(tmp_path), h)
    oa = S["evaluation"]["test"]["OA"]
    assert S["complete"] and S["headline"] and S["seeds"] == RC.SEEDS
    assert abs(oa["mean"] - np.mean(oas)) < 1e-12 and abs(oa["std_ddof1"] - np.std(oas, ddof=1)) < 1e-12
    assert abs(oa["std_ddof0"] - np.std(oas, ddof=0)) < 1e-12
    assert all("/fixed_split/" in r for r in S["run_dirs"])


def test_aggregation_refusals(tmp_path):
    cfg = RC.load_group_config("trento_clean")
    h = config_hash(cfg)
    for s in RC.SEEDS[:-1]:
        fake_run(tmp_path, "trento_clean", s)
    with pytest.raises(AGG.AggregationRefused, match="missing seeds"):
        AGG.summarise("trento_clean", str(tmp_path), h)
    part = AGG.summarise("trento_clean", str(tmp_path), h, allow_incomplete=True)
    assert part["complete"] is False and part["missing_seeds"] == [439]
    fake_run(tmp_path, "trento_clean", 439, hash_override="f" * 64)
    with pytest.raises(AGG.AggregationRefused, match="hash"):
        AGG.summarise("trento_clean", str(tmp_path), h)
    fake_run(tmp_path, "trento_clean", 439, protocol_override="released_code_intended")
    with pytest.raises(AGG.AggregationRefused, match="protocol"):
        AGG.summarise("trento_clean", str(tmp_path), h)


def test_clean_and_diagnostic_never_mixed(tmp_path):
    for s in RC.SEEDS:
        fake_run(tmp_path, "trento_clean", s)
        fake_run(tmp_path, "trento_diagnostic", s)
    c = AGG.summarise("trento_clean", str(tmp_path), config_hash(RC.load_group_config("trento_clean")))
    d = AGG.summarise("trento_diagnostic", str(tmp_path), config_hash(RC.load_group_config("trento_diagnostic")))
    assert all("/fixed_split/" in r and "released_code_intended" not in r for r in c["run_dirs"])
    assert all("/released_code_intended/" in r and "fixed_split" not in r for r in d["run_dirs"])
    assert c["headline"] and not d["headline"] and set(d["evaluation"]) == {"test_fixed", "eval_all_labelled"}


# ------------------------------------------------------------------ comparison
def test_comparison_layout_keeps_diagnostic_separate(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    for s in RC.SEEDS:
        fake_run(tmp_path, "trento_clean", s)
        fake_run(tmp_path, "trento_diagnostic", s)
    for g in ("trento_clean", "trento_diagnostic"):
        S = AGG.summarise(g, str(tmp_path), config_hash(RC.load_group_config(g)))
        json.dump(S, open(res / os.path.basename(RC.GROUPS[g]["summary"]), "w"))
    CMP.main(["--results-dir", str(res)])
    text = (res / "comparison.md").read_text(encoding="utf-8")
    head, _, tail = text.partition("## DIAGNOSTIC")
    assert "Table 8" in head and "released_code" not in head and "test_fixed" not in head
    assert tail and "INTENTIONAL" not in head and "leakage" in tail
    assert "no reproduced/not-reproduced verdict is computed" in text   # explicit no-verdict statement
    assert "| yes |" in head or "| no |" in head                         # CI column is informational only
    pub = yaml.safe_load(open(os.path.join(RC.ROOT, "docs", "published_results.yaml")))["trento"]
    assert f"| OA (%) | {pub['OA']['mean']:.2f} ± {pub['OA']['std']:.2f} |" in head


def test_comparison_row_difference_and_ci():
    st = {"mean": 99.5, "std_ddof1": 0.1, "n": 10}
    r = CMP.row("OA (%)", 99.76, 0.09, st)
    assert "| -0.26 |" in r and "| no |" in r                     # 99.76 outside 99.5 ± t*0.1/sqrt(10)


# ------------------------------------------------------------------ never overwrite / config conformance
def test_run_block_refuses_to_overwrite_completed_run_with_other_hash(tmp_path):
    fake_run(tmp_path, "trento_clean", 430, hash_override="a" * 64)
    cfg = RC.load_group_config("trento_clean")
    manifest = {"config_hashes": {"trento_clean": config_hash(cfg)}, "timeline": []}
    RC.write_manifest(str(tmp_path), manifest)
    with pytest.raises(RC.Halt, match="refusing to overwrite"):
        RC.run_block("trento_clean", [430], str(tmp_path), manifest, "cpu")
    assert json.load(open(os.path.join(run_dir(cfg, 430, str(tmp_path)), "metrics.json")))["config_hash"] == "a" * 64


def test_quarantine_removes_completion_status_but_preserves_files(tmp_path):
    cfg, d, _ = fake_run(tmp_path, "trento_clean", 431)
    files = sorted(os.listdir(d))
    moved = RC.quarantine(d)
    assert not os.path.exists(d) and moved.endswith(".invalid-1") and sorted(os.listdir(moved)) == files
    assert RC.completed_hash(d) is None                              # no longer counts as complete
    fake_run(tmp_path, "trento_clean", 431)
    assert RC.quarantine(d).endswith(".invalid-2")                   # never overwrites an earlier quarantine


def test_configs_conform_to_approved_settings_and_hashes_distinct():
    hashes = []
    for name, g in RC.GROUPS.items():
        cfg = RC.load_group_config(name)
        assert all(PF.get(cfg, k) == v for k, v in PF.approved_for(g["kind"]).items()), name
        if g["kind"] != "secondary":                                   # Group A: the original approved settings
            assert all(PF.get(cfg, k) == v for k, v in PF.APPROVED.items()), name
        assert cfg["experiment"]["protocol"] == RC.EXPECTED_PROTOCOL[g["kind"]]
        hashes.append(config_hash(cfg))
    assert len(set(hashes)) == len(RC.GROUPS) == 5
    subtrees = [os.path.normpath(os.path.dirname(RC.group_run_dir(RC.load_group_config(n), 430, "R")))
                for n in RC.GROUPS]
    assert len(set(subtrees)) == 5
