"""Phase 4C campaign runner and the single campaign definition (docs/PHASE4C_EXECUTION_PLAN.md).

    python scripts/run_campaign.py --pilot                 # Gate 1: Trento clean seed 430 only
    python scripts/run_campaign.py                         # all blocks in the approved order (after pilot approval)
    python scripts/run_campaign.py --blocks berlin_clean   # a subset of blocks

Requires a passed pre-flight (``experiments/campaign_manifest.json``, written by scripts/preflight.py). For every
run it enforces the FROZEN config hash, never overwrites a completed run, restarts interrupted runs from scratch
(training.experiment), and checks the halt conditions of plan Sec. 5.3 after each run; any violation halts the
campaign with all finished runs intact. Runs are strictly sequential. Clean and diagnostic runs live in disjoint
protocol subtrees and are never mixed.

Other campaign scripts import GROUPS / SEEDS / helpers from here (single source of truth).
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

SEEDS = list(range(430, 440))
GROUPS = {   # approved execution order (plan Sec. 3)
    "trento_clean": {"config": "configs/trento.yaml", "kind": "clean", "paper_table": "Table 8",
                     "summary": "results/trento_summary.json"},
    "augsburg_clean": {"config": "configs/augsburg.yaml", "kind": "clean", "paper_table": "Table 6",
                       "summary": "results/augsburg_summary.json"},
    "berlin_clean": {"config": "configs/berlin.yaml", "kind": "clean", "paper_table": "Table 5",
                     "summary": "results/berlin_summary.json"},
    "trento_diagnostic": {"config": "configs/trento_repo_protocol.yaml", "kind": "diagnostic", "paper_table": None,
                          "summary": "results/trento_released_code_diagnostic_summary.json"},
    # Group B (secondary, post-pilot; plan Sec. 13): clean split, 500 epochs, constant LR, final-epoch model.
    "trento_500ep": {"config": "configs/secondary/trento_500ep.yaml", "kind": "secondary", "paper_table": "Table 8",
                     "summary": "results/secondary_500ep/trento_summary.json", "group_a_counterpart": "trento_clean"},
}
EXPECTED_PROTOCOL = {"clean": "fixed_split", "diagnostic": "released_code_intended", "secondary": "fixed_split"}
EVAL_SETS = {"clean": ["test"], "diagnostic": ["test_fixed", "eval_all_labelled"], "secondary": ["test"]}
GROUP_B_OPTIONS = {"checkpoint_selection": "final_epoch", "lr_scheduler": "none", "early_stopping": "disabled"}
MANIFEST_NAME = "campaign_manifest.json"


# ------------------------------------------------------------------ shared helpers
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def load_group_config(name):
    from utils.config import load_config
    return load_config(os.path.join(ROOT, GROUPS[name]["config"]))


def output_root(cfg, root=None):
    return root or os.path.join(ROOT, cfg["experiment"]["output_root"])


def group_root(cfg, root):
    """The output root of a group inside a campaign root. A config's ``experiment.output_root`` is relative to the
    repository's ``experiments`` directory ('experiments' -> the campaign root itself; Group B's
    'experiments/secondary_500ep' -> <root>/secondary_500ep), so a group's runs never land in another group's tree,
    also when the campaign root is a test directory."""
    sub = os.path.relpath(cfg["experiment"]["output_root"].replace("\\", "/"), "experiments")
    if sub.startswith(".."):
        raise ValueError(f"output_root {cfg['experiment']['output_root']!r} must lie under experiments/")
    return os.path.normpath(os.path.join(root, sub))


def group_run_dir(cfg, seed, root):
    from training.experiment import run_dir
    return run_dir(cfg, seed, group_root(cfg, root))


def rel(path):
    """Repository-relative, forward-slash path (no absolute/local paths in reports)."""
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def manifest_path(root):
    return os.path.join(root, MANIFEST_NAME)


def read_manifest(root):
    p = manifest_path(root)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_manifest(root, m):
    os.makedirs(root, exist_ok=True)
    tmp = manifest_path(root) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, sort_keys=True)
    os.replace(tmp, manifest_path(root))


def log_event(root, event):
    m = read_manifest(root)
    m.setdefault("timeline", []).append(dict(event, time=now()))
    write_manifest(root, m)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def git_state():
    lines = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return {"head": git("rev-parse", "HEAD"),
            "tracked_changes": [l for l in lines if not l.startswith("??")],
            "untracked": sorted(l[3:] for l in lines if l.startswith("??"))}


def expected_eval_counts(cfg, set_name):
    d = cfg["dataset"]
    if set_name in ("test", "test_fixed"):
        return list(d["expected_test_counts"])
    if set_name == "eval_all_labelled":
        return [a + b for a, b in zip(d["expected_train_counts"], d["expected_test_counts"])]
    raise KeyError(set_name)


def independent_metrics(y_true, y_pred, K):
    """Metrics computed WITHOUT sklearn and without utils.metrics (independent re-implementation)."""
    y = np.asarray(y_true, dtype=np.int64); p = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((K, K), dtype=np.int64)
    for t, q in zip(y - 1, p - 1):
        cm[t, q] += 1
    n = int(cm.sum())
    oa = np.trace(cm) / n
    per = np.diag(cm) / cm.sum(axis=1)
    pe = sum(int(cm[i, :].sum()) * int(cm[:, i].sum()) for i in range(K)) / (n * n)
    return {"OA": float(oa), "AA": float(per.mean()), "Kappa": float((oa - pe) / (1 - pe)),
            "per_class_accuracy": [float(x) for x in per], "confusion_matrix": cm.tolist(), "n": n}


def check_run(run_dir, cfg, frozen_hash, seed, kind):
    """Halt conditions of plan Sec. 5.3 for one finished run. Returns a list of problems (empty = OK)."""
    problems = []
    mpath = os.path.join(run_dir, "metrics.json")
    if not os.path.isfile(mpath):
        return [f"{rel(run_dir)}: metrics.json missing"]
    m = json.load(open(mpath, encoding="utf-8"))
    t = m.get("training", {})
    if m.get("config_hash") != frozen_hash:
        problems.append("config hash differs from the frozen hash")
    if m.get("seed") != seed:
        problems.append(f"seed {m.get('seed')} != {seed}")
    if m.get("protocol") != EXPECTED_PROTOCOL[kind]:
        problems.append(f"protocol {m.get('protocol')} != {EXPECTED_PROTOCOL[kind]}")
    if t.get("lr_reductions") != 0:
        problems.append(f"lr_reductions = {t.get('lr_reductions')} (expected 0, audit H.6)")
    if t.get("n_nonfinite_batch_losses_total") != 1:
        problems.append(f"non-finite batch losses = {t.get('n_nonfinite_batch_losses_total')} (expected exactly 1)")
    if t.get("stop_reason") not in ("early_stop", "max_epochs"):
        problems.append(f"stop_reason = {t.get('stop_reason')}")
    required = ["config_resolved.yaml", "train_log.csv", "checkpoint.pt"]
    if kind == "secondary":
        # Group B: exactly max_epochs, no early stop, constant LR, final-epoch model, no best-val checkpoint
        max_ep = int(cfg["train"]["max_epochs"])
        lr = float(cfg["train"]["lr"])
        if t.get("epochs_run") != max_ep or t.get("stop_reason") != "max_epochs":
            problems.append(f"Group B ran {t.get('epochs_run')} epochs ({t.get('stop_reason')}), expected exactly {max_ep}")
        if t.get("initial_lr") != lr or t.get("final_lr") != lr:
            problems.append(f"Group B LR not constant at {lr}: initial {t.get('initial_lr')}, final {t.get('final_lr')}")
        opts = t.get("group_b_options", {})
        if any(opts.get(k) != v for k, v in GROUP_B_OPTIONS.items()) or opts.get("evaluated_epoch") != max_ep:
            problems.append(f"Group B options {opts} != {GROUP_B_OPTIONS} with evaluated_epoch {max_ep}")
        if os.path.exists(os.path.join(run_dir, "model_best.pt")):
            problems.append("Group B run contains model_best.pt (best-validation selection must not be used)")
    else:
        required.append("model_best.pt")
        if "group_b_options" in t:
            problems.append("Group A/diagnostic run carries Group B options")
    for f in required:
        if not os.path.isfile(os.path.join(run_dir, f)):
            problems.append(f"missing artifact {f}")
    K = int(cfg["dataset"]["num_classes"])
    for s in EVAL_SETS[kind]:
        ppath = os.path.join(run_dir, f"predictions_{s}.npz")
        if not os.path.isfile(ppath) or s not in m.get("evaluation", {}):
            problems.append(f"missing evaluation set {s}")
            continue
        p = np.load(ppath)
        exp = expected_eval_counts(cfg, s)
        counts = np.bincount(p["y_true"], minlength=K + 1)[1:].tolist()
        if len(p["y_pred"]) != sum(exp) or counts != exp:
            problems.append(f"{s}: coverage {len(p['y_pred'])} / class counts {counts} != expected {exp}")
        if len(np.unique(p["coords"][:, 0] * 100000 + p["coords"][:, 1])) != len(p["coords"]):
            problems.append(f"{s}: duplicate coordinates")
        ind = independent_metrics(p["y_true"], p["y_pred"], K)
        ev = m["evaluation"][s]
        if ind["confusion_matrix"] != ev["confusion_matrix"] or any(
                abs(ind[k] - ev[k]) > 1e-12 for k in ("OA", "AA", "Kappa")) or \
                any(abs(a - b) > 1e-12 for a, b in zip(ind["per_class_accuracy"], ev["per_class_accuracy"])):
            problems.append(f"{s}: metrics recomputed from predictions differ from metrics.json")
    return problems


def quarantine(run_dir):
    """A run that FAILED post-run validation loses its completion status: the directory is renamed to
    ``<dir>.invalid-<k>`` with every file preserved (never deleted), so it is neither skipped nor aggregated."""
    k = 1
    while os.path.exists(f"{run_dir}.invalid-{k}"):
        k += 1
    os.rename(run_dir, f"{run_dir}.invalid-{k}")
    return f"{run_dir}.invalid-{k}"


def completed_hash(run_dir):
    p = os.path.join(run_dir, "metrics.json")
    if not os.path.isfile(p):
        return None
    return json.load(open(p, encoding="utf-8")).get("config_hash")


# ------------------------------------------------------------------ campaign execution
class Halt(RuntimeError):
    pass


def run_block(name, seeds, root, manifest, device):
    from datasets import build_datasets
    from training.experiment import config_hash, run_experiment
    g = GROUPS[name]
    cfg = load_group_config(name)
    if name not in manifest.get("config_hashes", {}):
        raise Halt(f"{name}: config hash not frozen by pre-flight -- run scripts/preflight.py")
    frozen = manifest["config_hashes"][name]
    if config_hash(cfg) != frozen:
        raise Halt(f"{name}: current config hash {config_hash(cfg)[:16]} != frozen {frozen[:16]}")
    if cfg["experiment"]["protocol"] != EXPECTED_PROTOCOL[g["kind"]]:
        raise Halt(f"{name}: protocol {cfg['experiment']['protocol']} is not {EXPECTED_PROTOCOL[g['kind']]}")
    todo = []
    for s in seeds:
        d = group_run_dir(cfg, s, root)
        h = completed_hash(d)
        if h is not None and h != frozen:
            raise Halt(f"{rel(d)}: completed run with a different config hash -- refusing to overwrite")
        if h is None:
            todo.append(s)
    log_event(root, {"event": "block_start", "block": name, "seeds": seeds, "to_run": todo})
    print(f"\n=== block {name}: seeds {seeds} | to run {todo} | skip completed {sorted(set(seeds) - set(todo))}")
    bundle = build_datasets(cfg) if todo else None
    for s in seeds:
        d = group_run_dir(cfg, s, root)
        if s in todo:
            m = run_experiment(cfg, bundle, s, root=group_root(cfg, root), device=device)
        else:
            m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
            print(f"[skip] {rel(d)} (completed, matching hash)")
        problems = check_run(d, cfg, frozen, s, g["kind"])
        ev = {k: {"OA": round(100 * v["OA"], 4), "AA": round(100 * v["AA"], 4), "Kappa_x100": round(100 * v["Kappa"], 4)}
              for k, v in m["evaluation"].items()}
        log_event(root, {"event": "run_checked", "block": name, "seed": s, "run_dir": rel(d), "ok": not problems,
                         "problems": problems, "epochs_run": m["training"]["epochs_run"],
                         "best_epoch": m["training"]["best_epoch"], "stop_reason": m["training"]["stop_reason"],
                         "evaluation": ev})
        if problems:
            moved = quarantine(d) if s in todo else None     # never touch runs completed in earlier invocations
            raise Halt(f"{rel(d)}: HALT -- " + "; ".join(problems) +
                       (f" | run moved to {rel(moved)} (not complete; all files preserved)" if moved else ""))
        print(f"[check] {rel(d)}: all halt-condition checks passed")
    log_event(root, {"event": "block_done", "block": name})
    del bundle


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="Gate 1: Trento clean seed 430 only")
    ap.add_argument("--blocks", nargs="*", default=list(GROUPS))
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    root = args.output_root or os.path.join(ROOT, "experiments")
    manifest = read_manifest(root)
    if not manifest or not manifest.get("preflight", {}).get("passed"):
        sys.exit("pre-flight has not passed: run scripts/preflight.py first")
    gs = git_state()
    if gs["head"] != manifest["git_commit"] or gs["tracked_changes"]:
        sys.exit(f"code state differs from the pre-flight state (HEAD {gs['head'][:7]} vs "
                 f"{manifest['git_commit'][:7]}; tracked changes: {gs['tracked_changes']})")
    plan = [("trento_clean", [430])] if args.pilot else [(b, list(args.seeds)) for b in args.blocks]
    for b, _ in plan:
        if b not in GROUPS:
            sys.exit(f"unknown block {b}")
    log_event(root, {"event": "campaign_invocation", "pilot": args.pilot, "plan": plan})
    try:
        for b, seeds in plan:
            run_block(b, seeds, root, manifest, args.device)
    except Halt as e:
        log_event(root, {"event": "HALT", "reason": str(e)})
        print(f"\n*** CAMPAIGN HALTED: {e}")
        sys.exit(2)
    log_event(root, {"event": "invocation_done", "pilot": args.pilot})
    print("\nInvocation finished without halt.")


if __name__ == "__main__":
    main()
