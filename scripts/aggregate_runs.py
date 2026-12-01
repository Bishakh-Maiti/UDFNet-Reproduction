"""Aggregate completed runs per group (docs/PHASE4C_EXECUTION_PLAN.md Sec. 8).

    python scripts/aggregate_runs.py [--groups trento_clean ...] [--allow-incomplete]

Input selection is enforced: a clean group reads ONLY its ``<dataset>/fixed_split/seed_<n>/metrics.json`` and the
diagnostic ONLY ``trento/released_code_intended/...``. Every metrics.json must carry the group's protocol, its seed
and the config hash frozen in the campaign manifest; otherwise the script refuses. Without ``--allow-incomplete`` it
also refuses unless all ten seeds (430-439) are complete; with it, the summary is written but marked
``"complete": false`` (progress reports only, never final results).

Statistics in paper units (OA %, AA %, Kappa x100, per-class %): mean, std (ddof=1, approved), std (ddof=0), min, max.
Outputs: results/{trento,augsburg,berlin}_summary.json, results/trento_released_code_diagnostic_summary.json and
(Group B, separate directory) results/secondary_500ep/trento_summary.json, which additionally reports the final-epoch
training/validation values and confirms that every run completed exactly max_epochs.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_campaign import (ROOT, GROUPS, SEEDS, EXPECTED_PROTOCOL, EVAL_SETS, rel, read_manifest,  # noqa
                          load_group_config, group_run_dir)

import numpy as np  # noqa: E402


class AggregationRefused(RuntimeError):
    pass


def stats(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std_ddof1": float(a.std(ddof=1)) if len(a) > 1 else None,
            "std_ddof0": float(a.std(ddof=0)), "min": float(a.min()), "max": float(a.max()), "n": int(len(a)),
            "values": [float(x) for x in a]}


def collect(name, root, frozen_hash, allow_incomplete=False):
    g = GROUPS[name]
    cfg = load_group_config(name)
    runs, missing = [], []
    for s in SEEDS:
        d = group_run_dir(cfg, s, root)
        mp = os.path.join(d, "metrics.json")
        if not os.path.isfile(mp):
            missing.append(s)
            continue
        m = json.load(open(mp, encoding="utf-8"))
        if m.get("protocol") != EXPECTED_PROTOCOL[g["kind"]] or cfg["experiment"]["protocol"] != m.get("protocol"):
            raise AggregationRefused(f"{rel(d)}: protocol {m.get('protocol')} does not belong to group {name}")
        if m.get("dataset") != cfg["dataset"]["name"] or m.get("seed") != s:
            raise AggregationRefused(f"{rel(d)}: dataset/seed mismatch")
        if m.get("config_hash") != frozen_hash:
            raise AggregationRefused(f"{rel(d)}: config hash differs from the frozen hash")
        runs.append((s, d, m))
    if missing and not allow_incomplete:
        raise AggregationRefused(f"{name}: incomplete -- missing seeds {missing}")
    if not runs:
        raise AggregationRefused(f"{name}: no completed runs")
    return cfg, runs, missing


def summarise(name, root, frozen_hash, allow_incomplete=False):
    g = GROUPS[name]
    cfg, runs, missing = collect(name, root, frozen_hash, allow_incomplete)
    K = int(cfg["dataset"]["num_classes"])
    out = {"group": name, "kind": g["kind"], "dataset": cfg["dataset"]["name"],
           "protocol": cfg["experiment"]["protocol"], "headline": g["kind"] == "clean",
           "paper_table": g["paper_table"], "config_hash": frozen_hash, "seeds": [s for s, _, _ in runs],
           "missing_seeds": missing, "complete": not missing, "aug_seed": cfg["dataset"]["augmentation"]["aug_seed"],
           "class_names": cfg["dataset"]["class_names"], "run_dirs": [rel(d) for _, d, _ in runs],
           "std_convention": "std_ddof1 (sample std) is the reported value; std_ddof0 stored for reference",
           "evaluation": {}}
    for s_name in EVAL_SETS[g["kind"]]:
        ev = [m["evaluation"][s_name] for _, _, m in runs]
        out["evaluation"][s_name] = {
            "OA": stats([100 * e["OA"] for e in ev]), "AA": stats([100 * e["AA"] for e in ev]),
            "Kappa_x100": stats([100 * e["Kappa"] for e in ev]),
            "per_class": [stats([100 * e["per_class_accuracy"][k] for e in ev]) for k in range(K)],
            "hsi_only_OA": stats([100 * e["hsi_only"]["OA"] for e in ev]),
            "radar_only_OA": stats([100 * e["radar_only"]["OA"] for e in ev]),
            "n_pixels": ev[0]["n"]}
    tr = [m["training"] for _, _, m in runs]
    out["training"] = {"epochs_run": stats([t["epochs_run"] for t in tr]),
                       "best_epoch": stats([t["best_epoch"] for t in tr]),
                       "best_val_fused_acc_percent": stats([100 * t["best_val_fused_acc"] for t in tr]),
                       "stop_reasons": {r: sum(t["stop_reason"] == r for t in tr) for r in ("early_stop", "max_epochs")},
                       "lr_reductions_total": int(sum(t["lr_reductions"] for t in tr))}
    out["timing_seconds_informational"] = {
        "train": stats([m["timing_seconds"]["train"] for _, _, m in runs]),
        "evaluation": stats([m["timing_seconds"]["evaluation"] for _, _, m in runs]),
        "note": "informational only; hardware differs from the paper's"}
    if g["kind"] == "secondary":
        # Group B: final-epoch model evaluated; report the final epoch's training/validation values from the logs
        import csv
        last = [list(csv.DictReader(open(os.path.join(d, "train_log.csv"), encoding="utf-8")))[-1] for _, d, _ in runs]
        max_ep = int(cfg["train"]["max_epochs"])
        out["training"]["evaluated_checkpoint"] = "final epoch (checkpoint.pt); no best-validation selection"
        out["training"]["all_runs_completed_exactly_max_epochs"] = all(t["epochs_run"] == max_ep for t in tr)
        out["training"]["max_epochs"] = max_ep
        out["training"]["group_b_options"] = sorted({json.dumps(t.get("group_b_options"), sort_keys=True) for t in tr})
        out["final_epoch_log"] = {k: stats([float(r[k]) for r in last]) for k in
                                  ("train_loss_scaled_mean", "val_loss", "val_hsi_acc", "val_sar_acc",
                                   "val_fused_acc", "lr")}
        out["training"]["best_epoch_note"] = "best_epoch = epoch of maximum validation accuracy (informational only)"
    return out


def summary_path(results_dir, name):
    """Group summary path inside ``results_dir`` (``results/<x>`` in GROUPS -> ``<results_dir>/<x>``)."""
    return os.path.join(results_dir, os.path.relpath(GROUPS[name]["summary"], "results"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=list(GROUPS))
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--results-dir", default=None,
                    help="default: results/ (complete) or experiments/_progress/ (with --allow-incomplete)")
    args = ap.parse_args(argv)
    root = args.output_root or os.path.join(ROOT, "experiments")
    if args.results_dir is None:
        args.results_dir = os.path.join(root, "_progress") if args.allow_incomplete else os.path.join(ROOT, "results")
    manifest = read_manifest(root)
    if not manifest:
        sys.exit("no campaign manifest (run scripts/preflight.py)")
    rc = 0
    for name in args.groups:
        try:
            s = summarise(name, root, manifest["config_hashes"][name], args.allow_incomplete)
        except AggregationRefused as e:
            print(f"[refused] {e}"); rc = 1; continue
        path = summary_path(args.results_dir, name)
        if not s["complete"]:
            path = path.replace(".json", ".INCOMPLETE.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(s, f, indent=2, sort_keys=True); f.write("\n")
        ev = s["evaluation"][EVAL_SETS[GROUPS[name]["kind"]][0]]
        print(f"[{name}] {len(s['seeds'])} runs{' (INCOMPLETE)' if not s['complete'] else ''}: "
              f"OA {ev['OA']['mean']:.2f} ± {ev['OA']['std_ddof1'] or 0:.2f} | AA {ev['AA']['mean']:.2f} | "
              f"Kappa {ev['Kappa_x100']['mean']:.2f} -> {rel(path)}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
