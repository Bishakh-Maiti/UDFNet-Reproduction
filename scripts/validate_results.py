"""Independent validation of campaign results (docs/PHASE4C_EXECUTION_PLAN.md Sec. 9).

    python scripts/validate_results.py                                   # final: all 40 runs, all checks
    python scripts/validate_results.py --groups trento_clean --seeds 430 --repredict --report <path>   # pilot

Checks (each recorded with its outcome):
 1 inventory        completed runs present (exactly seeds 430-439 per group in final mode); no .partial; frozen hash
 2 metrics          every metric recomputed from predictions_*.npz with an implementation that uses neither sklearn
                    nor utils.metrics; confusion matrices exact, floats within 1e-12
 3 coverage         prediction coordinates == the fixed evaluation pixel set rebuilt DIRECTLY from the mask files
                    (Trento: split cache + allgrd), row-major; labels match; test-mask SHA-256 == dataset report
 4 checkpoint       (--repredict) model_best.pt reloaded into a fresh model reproduces the saved predictions:
                    full sets, except a 20,000-pixel random sample (seed 0) for Berlin
 5 training log     best_epoch == first argmax of val_fused_acc; stop reason consistent; LR == 1e-4 every epoch;
                    non-finite batch losses only in epoch 1 (exactly one)
 6 aggregation      (when complete summaries exist) mean/std recomputed from predictions == the summary
 7 bitwise re-run   (--rerun group:seed ...) retrain into experiments/_verify/ and compare bit-for-bit
 8 separation       clean, diagnostic and Group B summaries reference only their own output trees
 9 A/B cross-check  (Group B) epochs 1..E_A of each Group B log equal the Group A log of the same seed
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_campaign import (ROOT, GROUPS, SEEDS, EXPECTED_PROTOCOL, EVAL_SETS, rel, read_manifest,  # noqa: E402
                          load_group_config, independent_metrics, expected_eval_counts, now, group_run_dir,
                          group_root)

import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402


def fixed_sets_from_masks(cfg):
    """Evaluation pixel sets rebuilt directly from the label files (not via the dataset pipeline)."""
    from datasets.validation import mask_sha256
    from utils.config import resolve_repo_path
    p = cfg["dataset"]["paths"]
    if cfg["dataset"]["name"] == "trento":
        gt = sio.loadmat(p["labels"])[p["labels_key"]].astype(np.int64)
        z = np.load(resolve_repo_path(p["split_cache"]))
        test = np.zeros_like(gt)
        test[z["test"][:, 0], z["test"][:, 1]] = gt[z["test"][:, 0], z["test"][:, 1]]
        all_lab = gt
    else:
        test = sio.loadmat(p["test_labels"])[p["test_labels_key"]].astype(np.int64)
        all_lab = None
    out = {"test": test, "test_fixed": test}
    if all_lab is not None:
        out["eval_all_labelled"] = all_lab
    return out, mask_sha256(test)


def as_set(mask):
    r, c = np.nonzero(mask)
    return np.stack([r, c], 1), mask[r, c]


def read_log(d):
    return list(csv.DictReader(open(os.path.join(d, "train_log.csv"), encoding="utf-8")))


def run_tree(rel_dir):
    """Which output tree a (repository-relative) run directory belongs to."""
    r = rel_dir.replace("\\", "/")
    if "secondary_500ep/" in r:
        return "secondary"
    return "diagnostic" if "/released_code_intended/" in r else "clean"


def ab_logs_consistent(log_a, log_b):
    """Plan Sec. 13.4: Group B's first E_A epochs must reproduce the Group A log exactly (same data, seed and RNG
    consumption; Group A's scheduler cannot fire before epoch 51 and Group A stops at or before then). The scheduler
    counter column is excluded (Group B has no scheduler). Returns (consistent, E_A)."""
    strip = lambda r: {k: v for k, v in r.items() if k != "scheduler_num_bad_epochs"}  # noqa: E731
    ok = len(log_b) >= len(log_a) and all(strip(x) == strip(y) for x, y in zip(log_a, log_b[:len(log_a)]))
    return ok, len(log_a)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=list(GROUPS))
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="restrict (partial/pilot validation)")
    ap.add_argument("--repredict", action="store_true")
    ap.add_argument("--rerun", nargs="*", default=[], help="group:seed pairs to retrain into experiments/_verify")
    ap.add_argument("--berlin-sample", type=int, default=20000)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--report", default=os.path.join(ROOT, "results", "validation_report.json"))
    args = ap.parse_args(argv)
    root = args.output_root or os.path.join(ROOT, "experiments")
    manifest = read_manifest(root)
    if not manifest:
        sys.exit("no campaign manifest")
    final_mode = args.seeds is None
    seeds = SEEDS if final_mode else args.seeds
    report = {"time": now(), "mode": "final" if final_mode else "partial", "groups": args.groups, "seeds": seeds,
              "checks": []}
    dataset_report = json.load(open(os.path.join(ROOT, "results", "dataset_report.json"), encoding="utf-8"))

    def record(check, group, seed, ok, details=""):
        report["checks"].append({"check": check, "group": group, "seed": seed, "passed": bool(ok), "details": details})
        print(f"[{'PASS' if ok else 'FAIL'}] {check:12s} {group:18s} {seed if seed is not None else '':>4} {details}")

    run_dir = group_run_dir
    for name in args.groups:
        g = GROUPS[name]
        cfg = load_group_config(name)
        K = int(cfg["dataset"]["num_classes"])
        frozen = manifest["config_hashes"][name]
        base = os.path.dirname(run_dir(cfg, SEEDS[0], root))
        # 1. inventory
        partials = [e for e in (os.listdir(base) if os.path.isdir(base) else []) if e.endswith(".partial")]
        present = [s for s in seeds if os.path.isfile(os.path.join(run_dir(cfg, s, root), "metrics.json"))]
        ok = present == seeds and not partials
        record("inventory", name, None, ok, f"completed {len(present)}/{len(seeds)}; partial dirs {partials or 'none'}")
        sets, test_sha = fixed_sets_from_masks(cfg)
        rep_key = ("clean_fixed_split_protocol", cfg["dataset"]["name"]) if g["kind"] in ("clean", "secondary") \
            else ("released_code_diagnostic", "trento")
        exp_sha = dataset_report[rep_key[0]][rep_key[1]]["mask_sha256"]["test"]
        record("mask_identity", name, None, test_sha == exp_sha,
               f"test-mask sha256 {test_sha[:16]} vs dataset report {exp_sha[:16]}")
        bundle = None
        if args.repredict:
            from datasets import build_datasets
            from training.experiment import evaluation_sets
            bundle = build_datasets(cfg, log=lambda *a: None)
            eval_sets = evaluation_sets(bundle)
        per_run_metrics = {}
        for s in present:
            d = run_dir(cfg, s, root)
            m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
            record("hash", name, s, m.get("config_hash") == frozen and m.get("protocol") == EXPECTED_PROTOCOL[g["kind"]],
                   f"config hash {m.get('config_hash', '')[:16]}; protocol {m.get('protocol')}")
            for set_name in EVAL_SETS[g["kind"]]:
                p = np.load(os.path.join(d, f"predictions_{set_name}.npz"))
                # 2. independent metrics
                ind = independent_metrics(p["y_true"], p["y_pred"], K)
                ev = m["evaluation"][set_name]
                same = ind["confusion_matrix"] == ev["confusion_matrix"] and all(
                    abs(ind[k] - ev[k]) <= 1e-12 for k in ("OA", "AA", "Kappa")) and all(
                    abs(a - b) <= 1e-12 for a, b in zip(ind["per_class_accuracy"], ev["per_class_accuracy"]))
                record("metrics", name, s, same, f"{set_name}: OA {100*ind['OA']:.4f} AA {100*ind['AA']:.4f} "
                                                 f"Kappa {100*ind['Kappa']:.4f}")
                per_run_metrics.setdefault(set_name, []).append(ind)
                # 3. coverage / identity
                coords, labels = as_set(sets[set_name])
                cov = np.array_equal(p["coords"], coords) and np.array_equal(p["y_true"], labels) and \
                    np.bincount(labels, minlength=K + 1)[1:].tolist() == expected_eval_counts(cfg, set_name)
                record("coverage", name, s, cov, f"{set_name}: {len(coords):,} pixels, coordinates and labels "
                                                 f"{'identical to the mask-derived set' if cov else 'DIFFER'}")
                # 4. checkpoint -> predictions
                if args.repredict:
                    import torch
                    from models import build_model
                    from training.evaluation import predict
                    from utils.checkpoint import load_checkpoint
                    ds = eval_sets[set_name]
                    if cfg["dataset"]["name"] == "berlin" and args.berlin_sample < len(ds):
                        idx = np.sort(np.random.default_rng(0).choice(len(ds), args.berlin_sample, replace=False))
                        sub = type(ds).__new__(type(ds)); sub.__dict__.update(ds.__dict__)
                        sub.coords, sub.pixel_labels = ds.coords[idx], ds.pixel_labels[idx]
                        ds, ref, scope = sub, p["y_pred"][idx], f"sample {args.berlin_sample:,}"
                    else:
                        ref, scope = p["y_pred"], "full set"
                    ck_file = "checkpoint.pt" if g["kind"] == "secondary" else "model_best.pt"   # Group B: final epoch
                    model = build_model(cfg["dataset"], cfg["model"]).cuda()
                    load_checkpoint(model, os.path.join(d, ck_file), map_location="cuda")
                    again = predict(model, ds, cfg["eval"]["batch_size"], "cuda")["y_pred"]
                    record("checkpoint", name, s, np.array_equal(again, ref),
                           f"{set_name}: {ck_file} re-prediction identical ({scope})")
                    del model; torch.cuda.empty_cache()
            # 5. training log
            log = read_log(d)
            t = m["training"]
            acc = [float(r["val_fused_acc"]) for r in log]
            first_best = int(np.argmax(acc)) + 1
            lr_ok = all(float(r["lr"]) == 1e-4 for r in log)
            nf = [int(r["n_nonfinite_batch_losses"]) for r in log]
            patience, max_ep = cfg["train"]["early_stop_patience"], int(cfg["train"]["max_epochs"])
            if g["kind"] == "secondary":   # Group B: exactly max_ep epochs, no early stop, no best-val checkpoint
                stop_ok = (t["stop_reason"] == "max_epochs" and len(log) == max_ep and patience is None
                           and not os.path.exists(os.path.join(d, "model_best.pt")))
            else:
                stop_ok = (t["stop_reason"] == "early_stop" and int(log[-1]["n_no_improve"]) == int(patience)) or \
                          (t["stop_reason"] == "max_epochs" and len(log) == max_ep)
            ok = (t["best_epoch"] == first_best and t["epochs_run"] == len(log) and lr_ok and stop_ok
                  and nf[0] == 1 and sum(nf[1:]) == 0)
            record("training_log", name, s, ok, f"epochs {len(log)}, best {t['best_epoch']} (first argmax "
                                                f"{first_best}), stop {t['stop_reason']}, LR constant {lr_ok}, "
                                                f"non-finite per epoch {nf[:3]}{'...' if len(nf) > 3 else ''}")
        # 6. aggregation
        summ = os.path.join(ROOT, GROUPS[name]["summary"])
        if final_mode and os.path.isfile(summ):
            S = json.load(open(summ, encoding="utf-8"))
            ok = S["run_dirs"] == [rel(run_dir(cfg, s, root)) for s in SEEDS]
            for set_name, runs in per_run_metrics.items():
                for key, sk in (("OA", "OA"), ("AA", "AA"), ("Kappa", "Kappa_x100")):
                    v = np.array([100 * r[key] for r in runs])
                    ok &= abs(v.mean() - S["evaluation"][set_name][sk]["mean"]) <= 1e-9
                    ok &= abs(v.std(ddof=1) - S["evaluation"][set_name][sk]["std_ddof1"]) <= 1e-9
            record("aggregation", name, None, ok, "summary means/stds recomputed from predictions")
            # 8. separation: a summary references only its own output tree (clean / diagnostic / Group B)
            record("separation", name, None, all(run_tree(r) == g["kind"] for r in S["run_dirs"]),
                   f"summary references only {g['kind']} runs")
        # 9. Group A / Group B cross-check (plan Sec. 13.4): B's first E_A epochs == A's log for the same seed
        if g["kind"] == "secondary":
            cfg_a = load_group_config(g["group_a_counterpart"])
            for s in present:
                da, db = run_dir(cfg_a, s, root), run_dir(cfg, s, root)
                if not os.path.isfile(os.path.join(da, "metrics.json")):
                    record("ab_crosscheck", name, s, False, "Group A counterpart run missing")
                    continue
                same, n_a = ab_logs_consistent(read_log(da), read_log(db))
                record("ab_crosscheck", name, s, same,
                       f"Group B epochs 1-{n_a} {'identical to' if same else 'DIFFER FROM'} the Group A log "
                       f"(all columns except the scheduler counter)")
        del bundle
    # 7. bitwise re-run
    for spec in args.rerun:
        name, s = spec.split(":"); s = int(s)
        from datasets import build_datasets
        from training.experiment import run_experiment
        cfg = load_group_config(name)
        vroot = os.path.join(root, "_verify")
        b = build_datasets(cfg, log=lambda *a: None)
        mv = run_experiment(cfg, b, s, root=group_root(cfg, vroot), log=lambda *a: None)
        d0, d1 = run_dir(cfg, s, root), run_dir(cfg, s, vroot)
        m0 = json.load(open(os.path.join(d0, "metrics.json"), encoding="utf-8"))
        same = m0["evaluation"] == mv["evaluation"] and m0["training"] == mv["training"] and \
            read_log(d0) == read_log(d1) and all(
                np.array_equal(np.load(os.path.join(d0, f"predictions_{x}.npz"))["y_pred"],
                               np.load(os.path.join(d1, f"predictions_{x}.npz"))["y_pred"])
                for x in EVAL_SETS[GROUPS[name]["kind"]])
        record("bitwise_rerun", name, s, same, f"retrained into {rel(vroot)}: metrics, log and predictions identical")
    report["all_passed"] = all(c["passed"] for c in report["checks"])
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True); f.write("\n")
    print(f"\nVALIDATION {'PASSED' if report['all_passed'] else 'FAILED'} -> {rel(args.report)}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
