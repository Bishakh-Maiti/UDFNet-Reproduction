"""Group C: standalone entry point (docs/PHASE4C_EXECUTION_PLAN.md Sec. 16).

Group C = the Group A DIAGNOSTIC data pipeline (Trento released-code augment-before-split, audit H.2 R1-R10)
          + the Group B training protocol (exactly 500 epochs, constant LR 1e-4, no scheduler, no early stopping,
            final-epoch checkpoint evaluated; no model_best.pt).

It is STRICTLY ADDITIVE. It is not registered in scripts/run_campaign.py (GROUPS), it never reads or writes
experiments/campaign_manifest.json except to READ the frozen Group A/B hashes, and it writes only below
experiments/secondary_diagnostic_500ep/, experiments/_verify/secondary_diagnostic_500ep/ and
results/secondary_diagnostic_500ep/. It reuses, unchanged:
  * the data pipeline:      datasets.build_datasets (protocol released_code_intended -> datasets/repo_protocol.py)
  * training / evaluation:  training.experiment.run_experiment (Group B options come from the config only)
  * campaign helpers:       scripts/run_campaign.py (independent_metrics, expected_eval_counts, quarantine, ...),
                            scripts/validate_results.py (mask-derived pixel sets, A/B log comparison),
                            scripts/aggregate_runs.py (stats), scripts/preflight.py (approved settings, helpers)

    python group_c.py preflight [--skip-tests] [--skip-dataset-report]   # freezes the Group C hash (own manifest)
    python group_c.py run [--seeds 430 431 ...]                          # seeds 430-439, sequential, one process
    python group_c.py validate [--repredict]                             # independent validation (own report)
    python group_c.py aggregate                                          # results/secondary_diagnostic_500ep/
    python group_c.py report                                             # Group C report (B vs. C comparison)
    python group_c.py prefix-check --seed 430                            # retrain epochs 1..E_A into _verify and
                                                                         #   compare weights with Group A diagnostic
"""
import argparse
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import run_campaign as RC  # noqa: E402   (helpers only; Group C is deliberately NOT added to RC.GROUPS)

NAME = "trento_diagnostic_500ep"
CONFIG = "configs/secondary/trento_diagnostic_500ep.yaml"
A_DIAG = {"name": "trento_diagnostic", "config": "configs/trento_repo_protocol.yaml"}
A_CLEAN = {"name": "trento_clean", "config": "configs/trento.yaml"}
B = {"name": "trento_500ep", "config": "configs/secondary/trento_500ep.yaml"}
PROTOCOL = "released_code_intended"
EVAL_SETS = ["test_fixed", "eval_all_labelled"]     # identical to the Group A diagnostic
HEADLINE_SET = "test_fixed"                          # the 29,395 fixed Table-4 test pixels (same set as Group B 'test')
SEEDS = list(range(430, 440))
TREE = "experiments/secondary_diagnostic_500ep"
OVERRIDES = {"experiment.output_root": TREE, "train.early_stop_patience": None, "train.lr_scheduler.type": "none",
             "train.checkpoint_selection": "final_epoch"}     # the ONLY differences from the Group A diagnostic
GROUP_B_OPTIONS = dict(RC.GROUP_B_OPTIONS)
MANIFEST_NAME = "group_c_manifest.json"
RESULTS = os.path.join(ROOT, "results", "secondary_diagnostic_500ep")
SUMMARY = os.path.join(RESULTS, "trento_summary.json")
VALIDATION = os.path.join(RESULTS, "validation_report_trento_diagnostic_500ep.json")
REPORT = os.path.join(RESULTS, "trento_group_c_report.md")


class Halt(RuntimeError):
    pass


# ------------------------------------------------------------------ configuration and paths
def load_cfg(path=CONFIG):
    from utils.config import load_config
    return load_config(os.path.join(ROOT, path))


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        out.update(flat(v, p + k + ".") if isinstance(v, dict) else {p + k: v})
    return out


def config_differences(cfg_c, cfg_base):
    a, b = flat(cfg_base), flat(cfg_c)
    return {k: (a.get(k, "<absent>"), b.get(k, "<absent>")) for k in set(a) | set(b)
            if a.get(k, "<absent>") != b.get(k, "<absent>")}


def tree_root(cfg, root=None):
    """Root of the Group C tree (absolute). ``root`` overrides it (tests)."""
    return root or os.path.join(ROOT, cfg["experiment"]["output_root"])


def run_dir_c(cfg, seed, root=None):
    from training.experiment import run_dir
    return run_dir(cfg, seed, tree_root(cfg, root))


def a_diag_run_dir(seed, experiments_root=None):
    from training.experiment import run_dir
    return run_dir(load_cfg(A_DIAG["config"]), seed, experiments_root or os.path.join(ROOT, "experiments"))


def manifest_path(root):
    return os.path.join(root, MANIFEST_NAME)


def read_manifest(root):
    p = manifest_path(root)
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def write_manifest(root, m):
    os.makedirs(root, exist_ok=True)
    tmp = manifest_path(root) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, sort_keys=True)
    os.replace(tmp, manifest_path(root))


def log_event(root, event):
    m = read_manifest(root) or {}
    m.setdefault("timeline", []).append(dict(event, time=RC.now()))
    write_manifest(root, m)


def conformance_problems(cfg):
    """Group C config == approved released settings + exactly the four Group B overrides, on the diagnostic."""
    import preflight as PF
    probs = []
    approved = dict(PF.APPROVED)
    approved.update(OVERRIDES)
    for k, v in approved.items():
        if PF.get(cfg, k) != v:
            probs.append(f"{k} = {PF.get(cfg, k)} != approved {v}")
    if cfg["experiment"]["protocol"] != PROTOCOL or cfg["dataset"]["name"] != "trento":
        probs.append(f"protocol/dataset {cfg['experiment']['protocol']}/{cfg['dataset']['name']}")
    if list(cfg["experiment"]["seeds"]) != SEEDS:
        probs.append(f"seeds {cfg['experiment']['seeds']}")
    diff = config_differences(cfg, load_cfg(A_DIAG["config"]))
    if set(diff) != set(OVERRIDES):
        probs.append(f"differs from the Group A diagnostic config in {sorted(diff)}, expected {sorted(OVERRIDES)}")
    return probs


# ------------------------------------------------------------------ per-run halt conditions
def check_run_c(d, cfg, frozen_hash, seed):
    """Group C halt conditions: the Group B rules (scripts/run_campaign.check_run, kind 'secondary') applied to the
    diagnostic's evaluation sets. Returns a list of problems (empty = OK)."""
    problems = []
    mpath = os.path.join(d, "metrics.json")
    if not os.path.isfile(mpath):
        return [f"{RC.rel(d)}: metrics.json missing"]
    m = json.load(open(mpath, encoding="utf-8"))
    t = m.get("training", {})
    max_ep, lr = int(cfg["train"]["max_epochs"]), float(cfg["train"]["lr"])
    if m.get("config_hash") != frozen_hash:
        problems.append("config hash differs from the frozen hash")
    if m.get("seed") != seed:
        problems.append(f"seed {m.get('seed')} != {seed}")
    if m.get("protocol") != PROTOCOL:
        problems.append(f"protocol {m.get('protocol')} != {PROTOCOL}")
    if t.get("lr_reductions") != 0:
        problems.append(f"lr_reductions = {t.get('lr_reductions')} (expected 0)")
    if t.get("n_nonfinite_batch_losses_total") != 1:
        problems.append(f"non-finite batch losses = {t.get('n_nonfinite_batch_losses_total')} (expected exactly 1)")
    if t.get("epochs_run") != max_ep or t.get("stop_reason") != "max_epochs":
        problems.append(f"ran {t.get('epochs_run')} epochs ({t.get('stop_reason')}), expected exactly {max_ep}")
    if t.get("initial_lr") != lr or t.get("final_lr") != lr:
        problems.append(f"LR not constant at {lr}: initial {t.get('initial_lr')}, final {t.get('final_lr')}")
    opts = t.get("group_b_options", {})
    if any(opts.get(k) != v for k, v in GROUP_B_OPTIONS.items()) or opts.get("evaluated_epoch") != max_ep:
        problems.append(f"training options {opts} != {GROUP_B_OPTIONS} with evaluated_epoch {max_ep}")
    if os.path.exists(os.path.join(d, "model_best.pt")):
        problems.append("model_best.pt exists (best-validation selection must not be used)")
    for f in ("config_resolved.yaml", "train_log.csv", "checkpoint.pt"):
        if not os.path.isfile(os.path.join(d, f)):
            problems.append(f"missing artifact {f}")
    K = int(cfg["dataset"]["num_classes"])
    for s in EVAL_SETS:
        ppath = os.path.join(d, f"predictions_{s}.npz")
        if not os.path.isfile(ppath) or s not in m.get("evaluation", {}):
            problems.append(f"missing evaluation set {s}")
            continue
        p = np.load(ppath)
        exp = RC.expected_eval_counts(cfg, s)
        counts = np.bincount(p["y_true"], minlength=K + 1)[1:].tolist()
        if len(p["y_pred"]) != sum(exp) or counts != exp:
            problems.append(f"{s}: coverage {len(p['y_pred'])} / class counts {counts} != expected {exp}")
        if len(np.unique(p["coords"][:, 0] * 100000 + p["coords"][:, 1])) != len(p["coords"]):
            problems.append(f"{s}: duplicate coordinates")
        ind = RC.independent_metrics(p["y_true"], p["y_pred"], K)
        ev = m["evaluation"][s]
        if ind["confusion_matrix"] != ev["confusion_matrix"] or any(
                abs(ind[k] - ev[k]) > 1e-12 for k in ("OA", "AA", "Kappa")) or \
                any(abs(a - b) > 1e-12 for a, b in zip(ind["per_class_accuracy"], ev["per_class_accuracy"])):
            problems.append(f"{s}: metrics recomputed from predictions differ from metrics.json")
    return problems


# ------------------------------------------------------------------ campaign
def run_block_c(seeds, cfg, root, manifest, device="cuda", build=None, log=print):
    """Run the Group C seeds sequentially. Completed runs with the frozen hash are skipped, interrupted runs restart
    from scratch (training.experiment policy), a completed run with another hash halts (never overwritten), and a
    run that fails its checks is quarantined (files kept) and halts the block."""
    from training.experiment import config_hash, run_experiment
    if build is None:
        from datasets import build_datasets as build
    frozen = manifest.get("config_hash")
    if not frozen:
        raise Halt("Group C config hash not frozen -- run `python group_c.py preflight`")
    if config_hash(cfg) != frozen:
        raise Halt(f"current config hash {config_hash(cfg)[:16]} != frozen {frozen[:16]}")
    if cfg["experiment"]["protocol"] != PROTOCOL:
        raise Halt(f"protocol {cfg['experiment']['protocol']} is not {PROTOCOL}")
    todo = []
    for s in seeds:
        d = run_dir_c(cfg, s, root)
        h = RC.completed_hash(d)
        if h is not None and h != frozen:
            raise Halt(f"{d}: completed run with a different config hash -- refusing to overwrite")
        if h is None:
            todo.append(s)
    log(f"\n=== block {NAME}: seeds {list(seeds)} | to run {todo} | skip completed {sorted(set(seeds) - set(todo))}")
    bundle = build(cfg) if todo else None
    for s in seeds:
        d = run_dir_c(cfg, s, root)
        if s in todo:
            m = run_experiment(cfg, bundle, s, root=tree_root(cfg, root), device=device, log=log)
        else:
            m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
            log(f"[skip] {d} (completed, matching hash)")
        problems = check_run_c(d, cfg, frozen, s)
        log_event(tree_root(cfg, root), {
            "event": "run_checked", "block": NAME, "seed": s, "ok": not problems, "problems": problems,
            "epochs_run": m["training"]["epochs_run"], "stop_reason": m["training"]["stop_reason"],
            "evaluation": {k: {"OA": round(100 * v["OA"], 4), "AA": round(100 * v["AA"], 4),
                               "Kappa_x100": round(100 * v["Kappa"], 4)} for k, v in m["evaluation"].items()}})
        if problems:
            moved = RC.quarantine(d) if s in todo else None
            raise Halt(f"{d}: HALT -- " + "; ".join(problems) +
                       (f" | run moved to {moved} (not complete; all files preserved)" if moved else ""))
        log(f"[check] {d}: all halt-condition checks passed")
    log_event(tree_root(cfg, root), {"event": "block_done", "block": NAME})


def cmd_run(args):
    cfg = load_cfg()
    root = tree_root(cfg)
    manifest = read_manifest(root)
    if not manifest or not manifest.get("preflight", {}).get("passed"):
        sys.exit("Group C pre-flight has not passed: run `python group_c.py preflight` first")
    gs = RC.git_state()
    if gs["head"] != manifest["git_commit"] or gs["tracked_changes"]:
        sys.exit(f"code state differs from the Group C pre-flight state (HEAD {gs['head'][:7]} vs "
                 f"{manifest['git_commit'][:7]}; tracked changes: {gs['tracked_changes']})")
    log_event(root, {"event": "campaign_invocation", "seeds": args.seeds})
    try:
        run_block_c(args.seeds, cfg, None, manifest, args.device)
    except Halt as e:
        log_event(root, {"event": "HALT", "reason": str(e)})
        print(f"\n*** GROUP C HALTED: {e}")
        sys.exit(2)
    log_event(root, {"event": "invocation_done"})
    print("\nInvocation finished without halt.")


# ------------------------------------------------------------------ pre-flight (own manifest)
def cmd_preflight(args):
    import platform
    import shutil
    import preflight as PF
    from training.experiment import config_hash
    cfg = load_cfg()
    root = tree_root(cfg)
    py = sys.executable
    checks = []

    def record(name, ok, details):
        checks.append({"check": name, "passed": bool(ok), "details": details})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {details}")

    gs = RC.git_state()
    record("code_state", not gs["tracked_changes"],
           f"HEAD {gs['head'][:12]}; tracked changes: {gs['tracked_changes'] or 'none'}; untracked: {gs['untracked']}")
    if args.skip_tests:
        record("test_suite", True, "SKIPPED on request (recorded)")
    else:
        code, out = PF.run([py, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-W", "ignore::RuntimeWarning",
                            "-W", "ignore::UserWarning"])
        summary = [ln for ln in out.splitlines() if " passed" in ln or " failed" in ln or " error" in ln][-1:]
        record("test_suite", code == 0 and "skipped" not in " ".join(summary), " ".join(summary))
    code, out = PF.run([py, "scripts/verify_parameters.py"])
    record("parameter_counts", code == 0, "exact counts 931,514 / 947,003 / 955,324" if code == 0 else out[-500:])
    code, out = PF.run([py, "scripts/verify_against_original.py"])
    record("equivalence_with_original", code == 0 and "ALL EQUIVALENT" in out,
           "max |diff| = 0 for all datasets" if code == 0 else out[-500:])
    if args.skip_dataset_report:
        record("dataset_integrity", True, "SKIPPED on request (recorded)")
    else:
        regen = os.path.join(root, "_preflight", "dataset_report.json")
        os.makedirs(os.path.dirname(regen), exist_ok=True)
        code, out = PF.run([py, "scripts/inspect_datasets.py", "--json", regen])
        a = PF.sha256(regen) if os.path.isfile(regen) else None
        b = PF.sha256(os.path.join(ROOT, PF.COMMITTED_DATASET_REPORT))
        record("dataset_integrity", code == 0 and a == b,
               f"regenerated report sha256 {str(a)[:16]} vs committed {b[:16]} -> "
               f"{'byte-identical' if a == b else 'DIFFERENT'}")
    # Group A / B frozen hashes: READ ONLY from the campaign manifest; they must be unchanged
    ab = RC.read_manifest(os.path.join(ROOT, "experiments")) or {}
    ab_problems = [f"{n}: current {config_hash(RC.load_group_config(n))[:16]} != frozen {h[:16]}"
                   for n, h in (ab.get("config_hashes") or {}).items() if config_hash(RC.load_group_config(n)) != h]
    if set(ab.get("config_hashes") or {}) != set(RC.GROUPS):
        ab_problems.append(f"frozen A/B groups {sorted(ab.get('config_hashes') or {})} != {sorted(RC.GROUPS)}")
    if NAME in RC.GROUPS:
        ab_problems.append("Group C must not be registered in scripts/run_campaign.py GROUPS")
    record("group_a_b_hashes_unchanged", not ab_problems,
           "; ".join(ab_problems) or "all frozen Group A/B hashes unchanged: " +
           ", ".join(f"{k}={v[:16]}" for k, v in sorted(ab["config_hashes"].items())))
    h = config_hash(cfg)
    probs = conformance_problems(cfg)
    old = read_manifest(root)
    if old and old.get("config_hash") and old["config_hash"] != h:
        probs.append(f"config hash {h[:16]} differs from the frozen {old['config_hash'][:16]}")
    if h in (ab.get("config_hashes") or {}).values():
        probs.append("Group C hash collides with a Group A/B hash")
    record("config_conformance_and_hash", not probs,
           "; ".join(probs) or f"Group C = Group A diagnostic + exactly {sorted(OVERRIDES)}; hash {h[:16]}")
    iso = []
    base = os.path.dirname(run_dir_c(cfg, SEEDS[0]))
    if os.path.isdir(base):
        for e in sorted(os.listdir(base)):
            full = os.path.join(base, e)
            if e.endswith(".partial"):
                iso.append(f"interrupted run {e}")
            elif e.startswith("seed_") and "." not in e and RC.completed_hash(full) not in (None, h):
                iso.append(f"{e} has a different config hash")
    mine = os.path.normcase(os.path.normpath(root)) + os.sep
    for n in RC.GROUPS:
        other = os.path.normcase(os.path.normpath(os.path.dirname(
            RC.group_run_dir(RC.load_group_config(n), SEEDS[0], os.path.join(ROOT, "experiments"))))) + os.sep
        if other.startswith(mine) or mine.startswith(other):
            iso.append(f"Group C tree overlaps {n}")
    record("checkpoint_isolation", not iso, "; ".join(iso) or f"{RC.rel(root)} disjoint from all Group A/B subtrees")
    import torch
    from utils.config import missing_paths
    env = []
    cuda = torch.cuda.is_available()
    gpu_free = torch.cuda.mem_get_info()[0] / 2**30 if cuda else 0.0
    disk_free = shutil.disk_usage(ROOT).free / 2**30
    ram_free = PF.free_ram_gb()
    if not cuda: env.append("CUDA not available")
    if gpu_free < 1: env.append(f"free GPU memory {gpu_free:.1f} GB < 1 GB")
    if disk_free < 5: env.append(f"free disk {disk_free:.0f} GB < 5 GB")
    if ram_free < 3: env.append(f"free RAM {ram_free:.1f} GB < 3 GB")
    if missing_paths(cfg):
        env.append(f"dataset paths unresolved {missing_paths(cfg)}")
    environment = {"python": platform.python_version(), "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name(0) if cuda else None, "gpu_free_gb": round(gpu_free, 2),
                   "disk_free_gb": round(disk_free, 1), "ram_free_gb": round(ram_free, 1)}
    record("environment", not env, "; ".join(env) or f"GPU {environment['gpu']} ({gpu_free:.1f} GB free); disk "
                                                     f"{disk_free:.0f} GB; RAM {ram_free:.1f} GB; dataset paths resolve")
    passed = all(c["passed"] for c in checks)
    m = old or {"created": RC.now(), "timeline": []}
    m.update({"group": NAME, "config": CONFIG, "config_hash": h, "seeds": SEEDS, "git_commit": gs["head"],
              "group_a_b_frozen_hashes_read_only": ab.get("config_hashes"), "environment": environment,
              "preflight": {"passed": passed, "time": RC.now(), "checks": checks}})
    m.setdefault("preflight_history", []).append({"time": RC.now(), "passed": passed, "git_commit": gs["head"]})
    write_manifest(root, m)
    print(f"\nGROUP C PRE-FLIGHT {'PASSED' if passed else 'FAILED'}; manifest: {RC.rel(manifest_path(root))}")
    sys.exit(0 if passed else 1)


# ------------------------------------------------------------------ aggregation
def summarise_c(cfg, root, frozen_hash):
    import aggregate_runs as AGG
    runs, missing = [], []
    for s in SEEDS:
        d = run_dir_c(cfg, s, root)
        if not os.path.isfile(os.path.join(d, "metrics.json")):
            missing.append(s)
            continue
        problems = check_run_c(d, cfg, frozen_hash, s)
        if problems:
            raise Halt(f"{d}: refused -- " + "; ".join(problems))
        runs.append((s, d, json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))))
    if missing:
        raise Halt(f"incomplete -- missing seeds {missing}")
    K = int(cfg["dataset"]["num_classes"])
    stats = AGG.stats
    out = {"group": NAME, "kind": "secondary_diagnostic", "dataset": "trento", "protocol": PROTOCOL,
           "headline": False, "headline_set": HEADLINE_SET, "config_hash": frozen_hash, "seeds": SEEDS,
           "missing_seeds": [], "complete": True, "aug_seed": cfg["dataset"]["augmentation"]["aug_seed"],
           "class_names": cfg["dataset"]["class_names"], "run_dirs": [RC.rel(d) for _, d, _ in runs],
           "std_convention": "std_ddof1 (sample std) is the reported value; std_ddof0 stored for reference",
           "evaluation": {}}
    for s_name in EVAL_SETS:
        ev = [m["evaluation"][s_name] for _, _, m in runs]
        out["evaluation"][s_name] = {
            "OA": stats([100 * e["OA"] for e in ev]), "AA": stats([100 * e["AA"] for e in ev]),
            "Kappa_x100": stats([100 * e["Kappa"] for e in ev]),
            "per_class": [stats([100 * e["per_class_accuracy"][k] for e in ev]) for k in range(K)],
            "hsi_only_OA": stats([100 * e["hsi_only"]["OA"] for e in ev]),
            "radar_only_OA": stats([100 * e["radar_only"]["OA"] for e in ev]),
            "n_pixels": ev[0]["n"]}
    tr = [m["training"] for _, _, m in runs]
    last = [_read_log(d)[-1] for _, d, _ in runs]
    out["training"] = {"epochs_run": stats([t["epochs_run"] for t in tr]),
                       "best_epoch": stats([t["best_epoch"] for t in tr]),
                       "best_epoch_note": "best_epoch = epoch of maximum validation accuracy (informational only)",
                       "best_val_fused_acc_percent": stats([100 * t["best_val_fused_acc"] for t in tr]),
                       "stop_reasons": {r: sum(t["stop_reason"] == r for t in tr) for r in ("early_stop", "max_epochs")},
                       "lr_reductions_total": int(sum(t["lr_reductions"] for t in tr)),
                       "max_epochs": int(cfg["train"]["max_epochs"]),
                       "all_runs_completed_exactly_max_epochs": all(
                           t["epochs_run"] == int(cfg["train"]["max_epochs"]) for t in tr),
                       "evaluated_checkpoint": "final epoch (checkpoint.pt); no best-validation selection",
                       "group_b_options": sorted({json.dumps(t.get("group_b_options"), sort_keys=True) for t in tr})}
    out["final_epoch_log"] = {k: stats([float(r[k]) for r in last]) for k in
                              ("train_loss_scaled_mean", "val_loss", "val_hsi_acc", "val_sar_acc", "val_fused_acc",
                               "lr")}
    out["dataset_sizes"] = runs[0][2].get("dataset_sizes")
    out["timing_seconds_informational"] = {
        "train": stats([m["timing_seconds"]["train"] for _, _, m in runs]),
        "evaluation": stats([m["timing_seconds"]["evaluation"] for _, _, m in runs]),
        "note": "informational only; hardware differs from the paper's"}
    return out


def _read_log(d):
    import validate_results as VR
    return VR.read_log(d)


def cmd_aggregate(args):
    cfg = load_cfg()
    m = read_manifest(tree_root(cfg))
    if not m or not m.get("config_hash"):
        sys.exit("Group C hash not frozen")
    try:
        S = summarise_c(cfg, None, m["config_hash"])
    except Halt as e:
        sys.exit(f"[refused] {e}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(S, f, indent=2, sort_keys=True)
        f.write("\n")
    e = S["evaluation"][HEADLINE_SET]
    print(f"[{NAME}] 10 runs ({HEADLINE_SET}): OA {e['OA']['mean']:.2f} ± {e['OA']['std_ddof1']:.2f} | "
          f"AA {e['AA']['mean']:.2f} | Kappa {e['Kappa_x100']['mean']:.2f} -> {RC.rel(args.out)}")


# ------------------------------------------------------------------ independent validation
def validate_c(cfg, root=None, repredict=False, summary_path=SUMMARY, experiments_root=None, device="cuda"):
    import validate_results as VR
    exp_root = experiments_root or os.path.join(ROOT, "experiments")
    manifest = read_manifest(tree_root(cfg, root)) or {}
    frozen = manifest.get("config_hash")
    K = int(cfg["dataset"]["num_classes"])
    report = {"time": RC.now(), "group": NAME, "seeds": SEEDS, "checks": []}

    def record(check, seed, ok, details=""):
        report["checks"].append({"check": check, "group": NAME, "seed": seed, "passed": bool(ok), "details": details})
        print(f"[{'PASS' if ok else 'FAIL'}] {check:15s} {seed if seed is not None else '':>4} {details}")

    base = os.path.dirname(run_dir_c(cfg, SEEDS[0], root))
    partials = [e for e in (os.listdir(base) if os.path.isdir(base) else []) if e.endswith(".partial")]
    present = [s for s in SEEDS if os.path.isfile(os.path.join(run_dir_c(cfg, s, root), "metrics.json"))]
    record("inventory", None, present == SEEDS and not partials,
           f"completed {len(present)}/{len(SEEDS)}; partial dirs {partials or 'none'}")
    sets, test_sha = VR.fixed_sets_from_masks(cfg)
    dataset_report = json.load(open(os.path.join(ROOT, "results", "dataset_report.json"), encoding="utf-8"))
    exp_sha = dataset_report["released_code_diagnostic"]["trento"]["mask_sha256"]["test"]
    record("mask_identity", None, test_sha == exp_sha, f"test-mask sha256 {test_sha[:16]} vs dataset report {exp_sha[:16]}")
    eval_sets = None
    if repredict:
        from datasets import build_datasets
        from training.experiment import evaluation_sets
        eval_sets = evaluation_sets(build_datasets(cfg, log=lambda *a: None))
    per_run = {}
    for s in present:
        d = run_dir_c(cfg, s, root)
        m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
        record("hash", s, m.get("config_hash") == frozen and m.get("protocol") == PROTOCOL,
               f"config hash {m.get('config_hash', '')[:16]}; protocol {m.get('protocol')}")
        for set_name in EVAL_SETS:
            p = np.load(os.path.join(d, f"predictions_{set_name}.npz"))
            ind = RC.independent_metrics(p["y_true"], p["y_pred"], K)
            ev = m["evaluation"][set_name]
            same = ind["confusion_matrix"] == ev["confusion_matrix"] and all(
                abs(ind[k] - ev[k]) <= 1e-12 for k in ("OA", "AA", "Kappa")) and all(
                abs(a - b) <= 1e-12 for a, b in zip(ind["per_class_accuracy"], ev["per_class_accuracy"]))
            record("metrics", s, same, f"{set_name}: OA {100*ind['OA']:.4f} AA {100*ind['AA']:.4f} "
                                       f"Kappa {100*ind['Kappa']:.4f}")
            per_run.setdefault(set_name, []).append(ind)
            coords, labels = VR.as_set(sets[set_name])
            cov = np.array_equal(p["coords"], coords) and np.array_equal(p["y_true"], labels) and \
                np.bincount(labels, minlength=K + 1)[1:].tolist() == RC.expected_eval_counts(cfg, set_name)
            record("coverage", s, cov, f"{set_name}: {len(coords):,} pixels, coordinates and labels "
                                       f"{'identical to the mask-derived set' if cov else 'DIFFER'}")
            if repredict:
                import torch
                from models import build_model
                from training.evaluation import predict
                from utils.checkpoint import load_checkpoint
                model = build_model(cfg["dataset"], cfg["model"]).to(device)
                load_checkpoint(model, os.path.join(d, "checkpoint.pt"), map_location=device)
                again = predict(model, eval_sets[set_name], cfg["eval"]["batch_size"], device)["y_pred"]
                record("checkpoint", s, np.array_equal(again, p["y_pred"]),
                       f"{set_name}: checkpoint.pt (final epoch) re-prediction identical (full set)")
                del model
                torch.cuda.empty_cache()
        log = VR.read_log(d)
        t = m["training"]
        acc = [float(r["val_fused_acc"]) for r in log]
        nf = [int(r["n_nonfinite_batch_losses"]) for r in log]
        lr_ok = all(float(r["lr"]) == float(cfg["train"]["lr"]) for r in log)
        ok = (t["best_epoch"] == int(np.argmax(acc)) + 1 and t["epochs_run"] == len(log) == int(cfg["train"]["max_epochs"])
              and t["stop_reason"] == "max_epochs" and cfg["train"]["early_stop_patience"] is None and lr_ok
              and all(r["scheduler_num_bad_epochs"] == "" for r in log)
              and not os.path.exists(os.path.join(d, "model_best.pt")) and nf[0] == 1 and sum(nf[1:]) == 0)
        record("training_log", s, ok, f"epochs {len(log)}, stop {t['stop_reason']}, LR constant {lr_ok}, no scheduler, "
                                      f"no model_best.pt, non-finite per epoch {nf[:3]}...")
        # Group A diagnostic cross-check (plan Sec. 13.4 applied to C): epochs 1..E_A identical
        da = a_diag_run_dir(s, exp_root)
        if not os.path.isfile(os.path.join(da, "metrics.json")):
            record("ac_crosscheck", s, False, "Group A diagnostic counterpart run missing")
        else:
            same, n_a = VR.ab_logs_consistent(VR.read_log(da), log)
            record("ac_crosscheck", s, same, f"Group C epochs 1-{n_a} {'identical to' if same else 'DIFFER FROM'} the "
                                             "Group A diagnostic log (all columns except the scheduler counter)")
        # evaluation population: identical to Group B's 'test' set (same 29,395 fixed pixels)
        db = RC.group_run_dir(RC.load_group_config(B["name"]), s, exp_root)
        pb = os.path.join(db, "predictions_test.npz")
        if os.path.isfile(pb):
            qb, qc = np.load(pb), np.load(os.path.join(d, f"predictions_{HEADLINE_SET}.npz"))
            record("population", s, np.array_equal(qb["coords"], qc["coords"]) and
                   np.array_equal(qb["y_true"], qc["y_true"]),
                   f"Group C {HEADLINE_SET} pixels/labels identical to Group B 'test' ({len(qc['coords']):,} pixels)")
    if os.path.isfile(summary_path) and present == SEEDS:
        S = json.load(open(summary_path, encoding="utf-8"))
        ok = S["run_dirs"] == [RC.rel(run_dir_c(cfg, s, root)) for s in SEEDS] and S["config_hash"] == frozen
        for set_name, runs in per_run.items():
            for key, sk in (("OA", "OA"), ("AA", "AA"), ("Kappa", "Kappa_x100")):
                v = np.array([100 * r[key] for r in runs])
                ok &= abs(v.mean() - S["evaluation"][set_name][sk]["mean"]) <= 1e-9
                ok &= abs(v.std(ddof=1) - S["evaluation"][set_name][sk]["std_ddof1"]) <= 1e-9
        record("aggregation", None, ok, "summary means/stds recomputed from predictions")
        tree = TREE.rstrip("/") + "/"
        record("separation", None, all(r.startswith(tree) for r in S["run_dirs"]),
               f"summary references only {tree} runs")
    report["all_passed"] = all(c["passed"] for c in report["checks"])
    return report


def cmd_validate(args):
    cfg = load_cfg()
    rep = validate_c(cfg, repredict=args.repredict, summary_path=args.summary)
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, indent=2, sort_keys=True)
        f.write("\n")
    n = len(rep["checks"])
    print(f"\nGROUP C VALIDATION {'PASSED' if rep['all_passed'] else 'FAILED'} "
          f"({sum(c['passed'] for c in rep['checks'])}/{n}) -> {RC.rel(args.report)}")
    sys.exit(0 if rep["all_passed"] else 1)


# ------------------------------------------------------------------ prefix check (weights), optional
def cmd_prefix_check(args):
    """Retrain the Group C config for exactly E_A epochs (E_A = length of the Group A diagnostic run of the same
    seed) into experiments/_verify/secondary_diagnostic_500ep and compare the final weights bit-for-bit with the
    Group A diagnostic checkpoint.pt (its last epoch) and the logs row-for-row. Trains E_A epochs on the GPU."""
    import torch
    import validate_results as VR
    from datasets import build_datasets
    from training.experiment import run_experiment
    cfg = load_cfg()
    da = a_diag_run_dir(args.seed)
    e_a = json.load(open(os.path.join(da, "metrics.json"), encoding="utf-8"))["training"]["epochs_run"]
    v = copy.deepcopy(cfg)
    v["train"]["max_epochs"] = e_a
    vroot = os.path.join(ROOT, "experiments", "_verify", "secondary_diagnostic_500ep")
    run_experiment(v, build_datasets(v), args.seed, root=vroot, device=args.device)
    dv = run_dir_c(v, args.seed, vroot)
    ca = torch.load(os.path.join(da, "checkpoint.pt"), map_location="cpu", weights_only=True)["state_dict"]
    cv = torch.load(os.path.join(dv, "checkpoint.pt"), map_location="cpu", weights_only=True)["state_dict"]
    w_same = ca.keys() == cv.keys() and all(torch.equal(ca[k], cv[k]) for k in ca)
    l_same, _ = VR.ab_logs_consistent(VR.read_log(da), VR.read_log(dv))
    print(f"seed {args.seed}: E_A = {e_a}; weights after epoch {e_a} identical: {w_same}; logs identical: {l_same}")
    sys.exit(0 if (w_same and l_same) else 1)


# ------------------------------------------------------------------ report
def write_report(out_path=REPORT, c_summary=SUMMARY, results_dir=os.path.join(ROOT, "results"),
                 validation=VALIDATION):
    import yaml
    J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
    PUB = yaml.safe_load(open(os.path.join(ROOT, "docs", "published_results.yaml"), encoding="utf-8"))["trento"]
    C = J(c_summary)
    A = J(os.path.join(results_dir, "trento_summary.json"))
    D = J(os.path.join(results_dir, "trento_released_code_diagnostic_summary.json"))
    Bs = J(os.path.join(results_dir, "secondary_500ep", "trento_summary.json"))
    V = J(validation)
    DRall = J(os.path.join(ROOT, "results", "dataset_report.json"))
    DR = DRall["released_code_diagnostic"]["trento"]
    CL = DRall["clean_fixed_split_protocol"]["trento"]
    assert C["complete"] and A["complete"] and D["complete"] and Bs["complete"]
    ec, eb, ea, ed = (C["evaluation"][HEADLINE_SET], Bs["evaluation"]["test"], A["evaluation"]["test"],
                      D["evaluation"]["test_fixed"])
    pm = lambda st: f"{st['mean']:.2f} ± {st['std_ddof1']:.2f}"  # noqa: E731
    cls = C["class_names"]
    sz = DR["class_counts_samples"]
    px = DR["distinct_source_pixels"]
    lk = DR["intentional_leakage"]
    o = []
    w = o.append
    w("# Trento Group C (secondary analysis): released-code augment-before-split + 500 epochs, final-epoch model")
    w("")
    w("Generated by `python group_c.py report` from saved outputs only. Std is the sample std (ddof = 1) over 10 "
      "runs, and Kappa is reported ×100. The paper reference is the UDFNet column of Table 8. **Secondary analysis:** "
      "it never replaces, selects or adjusts the Group A headline. It does **not** establish how the paper's "
      "results were obtained, and no claim that the paper's scores were inflated follows from it.")
    w("")
    w("## Protocol")
    w("")
    w(f"* Config `{CONFIG}` (frozen hash `{C['config_hash'][:16]}`), run through `group_c.py`.")
    w("* **Data pipeline:** identical to the Group A diagnostic (`configs/trento_repo_protocol.yaml`; audit H.2 R1–R10). "
      "Every one of the 30,214 labelled pixels is augmented ×3, then the released split is applied.")
    w("* **Training:** identical to Group B (exactly 500 epochs, constant LR 1e-4, no scheduler, no early stopping, "
      "final-epoch `checkpoint.pt` evaluated, no `model_best.pt`).")
    w("* **Only differences from the Group A diagnostic:** `experiment.output_root`, `train.early_stop_patience: null`, "
      "`train.lr_scheduler.type: none`, `train.checkpoint_selection: final_epoch`.")
    w("")
    w("## Training and evaluation populations")
    w("")
    w("| Set | Samples | Distinct source pixels | Notes |")
    w("|---|---|---|---|")
    w(f"| Training | {sum(sz['train']):,} augmented samples | {px['train']:,} | released split chain |")
    w(f"| Validation | {sum(sz['val']):,} augmented samples | {px['val']:,} | 20 % stratified split of the released "
      "training samples |")
    w(f"| Released 'test' (held out by the released split; **not evaluated**) | {sum(sz['released_test']):,} "
      f"augmented samples | {px['released_test']:,} | |")
    w(f"| **Evaluated: `test_fixed`** | {ec['n_pixels']:,} unaugmented pixels, each once | {ec['n_pixels']:,} | "
      "the fixed Table-4 test pixels: the same set as Group B's `test` (checked per seed) |")
    w(f"| Evaluated: `eval_all_labelled` | {C['evaluation']['eval_all_labelled']['n_pixels']:,} unaugmented pixels | "
      f"{C['evaluation']['eval_all_labelled']['n_pixels']:,} | what the released `mainqmf` scores (includes training "
      "pixels) |")
    w("")
    w(f"**Leakage (intentional, inherited):** {lk['distinct_source_pixels_in_train_or_val']:,} distinct pixels supply "
      f"the training and validation samples. **{lk['fixed_test_pixels_with_copies_in_train_or_val']:,} of them are "
      f"fixed Table-4 test pixels**, i.e. {100 * lk['fixed_test_pixels_with_copies_in_train_or_val'] / ec['n_pixels']:.2f} "
      f"% of the {ec['n_pixels']:,} evaluated `test_fixed` pixels have augmented copies in training or validation. "
      f"Group B (clean split) has the **same numbers of samples** ({sum(CL['class_counts_samples']['train']):,} "
      f"training / {sum(CL['class_counts_samples']['val']):,} validation), but they come from "
      f"{CL['distinct_source_pixels']['train']:,} + {CL['distinct_source_pixels']['val']:,} Table-4 training pixels "
      "(three augmented variants each), none of which is a test pixel.")
    w("")
    w("## Main question: Group B vs. Group C (same 500-epoch, final-epoch training)")
    w("")
    w("| Metric | Paper | Group B (clean split) | Group C (augment-before-split) | Δ C − B | Group A clean | Group A diagnostic |")
    w("|---|---|---|---|---|---|---|")
    for label, key, pk in (("OA (%)", "OA", "OA"), ("AA (%)", "AA", "AA"), ("Kappa (×100)", "Kappa_x100", "Kappa")):
        w(f"| {label} | {PUB[pk]['mean']:.2f} ± {PUB[pk]['std']:.2f} | {pm(eb[key])} | **{pm(ec[key])}** | "
          f"{ec[key]['mean'] - eb[key]['mean']:+.2f} | {pm(ea[key])} | {pm(ed[key])} |")
    for i, c in enumerate(cls):
        w(f"| {i + 1}. {c} (%) | {PUB['per_class'][i]:.2f} | {pm(eb['per_class'][i])} | {pm(ec['per_class'][i])} | "
          f"{ec['per_class'][i]['mean'] - eb['per_class'][i]['mean']:+.2f} | {pm(ea['per_class'][i])} | "
          f"{pm(ed['per_class'][i])} |")
    w("")
    w("All columns are evaluated on the same 29,395 fixed Table-4 test pixels.")
    w("")
    w("### Per seed (OA %, fixed test pixels)")
    w("")
    w("| Seed | Group B | Group C | Δ C − B | Group A diagnostic | Δ C − A diagnostic |")
    w("|---|---|---|---|---|---|")
    dcb = []
    for i, s in enumerate(C["seeds"]):
        b_, c_, d_ = eb["OA"]["values"][i], ec["OA"]["values"][i], ed["OA"]["values"][i]
        dcb.append(c_ - b_)
        w(f"| {s} | {b_:.2f} | {c_:.2f} | {c_ - b_:+.2f} | {d_:.2f} | {c_ - d_:+.2f} |")
    dcb = np.array(dcb)
    w("")
    w(f"Paired OA difference C − B: mean {dcb.mean():+.2f}, std {dcb.std(ddof=1):.2f}, range {dcb.min():+.2f} to "
      f"{dcb.max():+.2f}; C higher on {int((dcb > 0).sum())} of 10 seeds (descriptive; no test pre-registered).")
    w("")
    eal = C["evaluation"]["eval_all_labelled"]
    w(f"On all labelled pixels (`eval_all_labelled`, the released `mainqmf` population): Group C {pm(eal['OA'])} OA, "
      f"Group A diagnostic {pm(D['evaluation']['eval_all_labelled']['OA'])}.")
    w("")
    w("## Validation and integrity")
    w("")
    cnt = {}
    for c in V["checks"]:
        cnt.setdefault(c["check"], [0, 0])[0 if c["passed"] else 1] += 1
    w(f"`{RC.rel(validation)}`: **{sum(v[0] for v in cnt.values())}/{sum(sum(v) for v in cnt.values())} checks "
      f"passed**.")
    w("")
    w("| Check | Passed |")
    w("|---|---|")
    for k, (p, f) in cnt.items():
        w(f"| {k} | {p}/{p + f} |")
    w("")
    w("## Interpretation limits")
    w("")
    w("* Groups B and C share the training protocol and the evaluated pixels. They differ in the data pipeline, which "
      "differs in **two** ways at once: (1) augmented copies of test pixels are in training/validation (leakage), and "
      "(2) the training samples come from a different, larger set of distinct pixels drawn from the whole scene "
      f"({lk['distinct_source_pixels_in_train_or_val']:,} vs. "
      f"{CL['distinct_source_pixels']['train'] + CL['distinct_source_pixels']['val']:,}). These runs cannot separate "
      "the two effects.")
    w("* Whatever the size of Δ C − B, it does not show how the paper's numbers were produced. The paper's exact "
      "evaluation split must still be established from its methodology or the authors' code.")
    w("")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(o) + "\n")
    print(f"written {RC.rel(out_path)}")


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--skip-dataset-report", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("validate")
    p.add_argument("--repredict", action="store_true")
    p.add_argument("--summary", default=SUMMARY)
    p.add_argument("--report", default=VALIDATION)
    p = sub.add_parser("aggregate")
    p.add_argument("--out", default=SUMMARY)
    p = sub.add_parser("report")
    p.add_argument("--out", default=REPORT)
    p.add_argument("--summary", default=SUMMARY)
    p.add_argument("--validation", default=VALIDATION)
    p = sub.add_parser("prefix-check")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if getattr(args, "seeds", None) is not None and any(s not in SEEDS for s in args.seeds):
        sys.exit(f"seeds must be within {SEEDS[0]}-{SEEDS[-1]}")
    {"preflight": cmd_preflight, "run": cmd_run, "validate": cmd_validate, "aggregate": cmd_aggregate,
     "prefix-check": cmd_prefix_check,
     "report": lambda a: write_report(a.out, a.summary, validation=a.validation)}[args.cmd](args)


if __name__ == "__main__":
    main()
