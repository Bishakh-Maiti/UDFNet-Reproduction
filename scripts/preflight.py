"""Phase 4C pre-flight (Gate 0; docs/PHASE4C_EXECUTION_PLAN.md Sec. 7). Writes experiments/campaign_manifest.json.

    python scripts/preflight.py [--skip-tests] [--skip-dataset-report]

Checks (all must pass):
 1. code state: no staged/modified TRACKED files; records HEAD and the SHA-256 of every untracked file (e.g. the
    not-yet-committed campaign tools) so the exact code used is on record;
 2. full test suite passes;
 3. exact parameter counts (verify_parameters.py) and zero difference from the original (verify_against_original.py);
 4. dataset integrity: the dataset report is regenerated and must be byte-identical to results/dataset_report.json;
 5. config conformance with the approved settings; config hashes computed and FROZEN (an existing manifest's frozen
    hashes must match);
 6. checkpoint isolation: target subtrees hold no runs, or only completed runs with the frozen hash; no .partial;
    clean and diagnostic subtrees disjoint; experiments/_smoke ignored;
 7. environment: CUDA, free GPU memory > 1 GB, free disk > 5 GB, free RAM > 3 GB, local dataset paths resolve.
"""
import argparse
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_campaign import (ROOT, GROUPS, SEEDS, EXPECTED_PROTOCOL, now, rel, read_manifest, write_manifest,  # noqa
                          git_state, load_group_config, group_run_dir)

APPROVED = {  # docs/PHASE4A_TRAINING_AUDIT.md / PHASE4C_EXECUTION_PLAN.md Sec. 2
    "train.optimizer": "adam", "train.lr": 1e-4, "train.weight_decay": 1e-5, "train.batch_size": 64,
    "train.grad_accum_steps": 3, "train.max_epochs": 500, "train.early_stop_patience": 20,
    "train.lr_scheduler.mode": "max", "train.lr_scheduler.patience": 50, "train.lr_scheduler.factor": 0.3,
    "train.rank_loss_weight": 1.0, "train.l1_sparsity.enabled": False, "dataset.patch_size": 11,
    "dataset.val_ratio": 0.2, "dataset.val_random_state": 128, "dataset.augmentation.aug_seed": 430,
    "dataset.augmentation.copies": 3, "dataset.augmentation.noise_std": 0.02, "eval.batch_size": 200,
    "model.hidden_size": 128, "model.num_reslayer": 2, "model.bn_threshold": 0.02,
}
ABSENT = "<absent>"
# Group A (clean and diagnostic): released scheduler and best-validation selection (key absent = released default)
APPROVED_GROUP_A_EXTRA = {"train.lr_scheduler.type": "reduce_on_plateau", "train.checkpoint_selection": ABSENT}
# Group B (plan Sec. 13): identical to Group A except these four settings
APPROVED_GROUP_B_OVERRIDES = {"train.early_stop_patience": None, "train.lr_scheduler.type": "none",
                              "train.checkpoint_selection": "final_epoch",
                              "experiment.output_root": "experiments/secondary_500ep"}


def approved_for(kind):
    a = dict(APPROVED)
    a.update(APPROVED_GROUP_B_OVERRIDES if kind == "secondary" else APPROVED_GROUP_A_EXTRA)
    return a


COMMITTED_DATASET_REPORT = "results/dataset_report.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get(cfg, dotted):
    node = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return ABSENT
        node = node[k]
    return node


def run(cmd, timeout=3600):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)


def free_ram_gb():
    if platform.system() == "Windows":
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS(); ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return ms.ullAvailPhys / 2**30
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tests", action="store_true", help="(only for re-checks; recorded in the manifest)")
    ap.add_argument("--skip-dataset-report", action="store_true", help="(only for re-checks; recorded)")
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args(argv)
    root = args.output_root or os.path.join(ROOT, "experiments")
    py = sys.executable
    checks = []

    def record(name, ok, details):
        checks.append({"check": name, "passed": bool(ok), "details": details})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {details if isinstance(details, str) else ''}")

    # 1. code state
    gs = git_state()
    untracked = {f: sha256(os.path.join(ROOT, f)) for f in gs["untracked"] if os.path.isfile(os.path.join(ROOT, f))}
    record("code_state", not gs["tracked_changes"],
           f"HEAD {gs['head'][:12]}; tracked changes: {gs['tracked_changes'] or 'none'}; "
           f"untracked files recorded: {len(untracked)}")

    # 2. tests
    if args.skip_tests:
        record("test_suite", True, "SKIPPED on request (recorded)")
    else:
        code, out = run([py, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-W", "ignore::RuntimeWarning",
                         "-W", "ignore::UserWarning"])
        summary = [l for l in out.splitlines() if " passed" in l or " failed" in l or " error" in l][-1:]
        record("test_suite", code == 0 and "skipped" not in " ".join(summary), " ".join(summary))

    # 3. architecture
    code, out = run([py, "scripts/verify_parameters.py"])
    record("parameter_counts", code == 0, "exact counts 931,514 / 947,003 / 955,324" if code == 0 else out[-500:])
    code, out = run([py, "scripts/verify_against_original.py"])
    record("equivalence_with_original", code == 0 and "ALL EQUIVALENT" in out,
           "max |diff| = 0 for all datasets" if code == 0 else out[-500:])

    # 4. dataset integrity
    if args.skip_dataset_report:
        record("dataset_integrity", True, "SKIPPED on request (recorded)")
    else:
        regen = os.path.join(root, "_preflight", "dataset_report.json")
        os.makedirs(os.path.dirname(regen), exist_ok=True)
        code, out = run([py, "scripts/inspect_datasets.py", "--json", regen])
        a, b = sha256(regen) if os.path.isfile(regen) else None, sha256(os.path.join(ROOT, COMMITTED_DATASET_REPORT))
        record("dataset_integrity", code == 0 and a == b,
               f"regenerated report sha256 {str(a)[:16]} vs committed {b[:16]} -> "
               f"{'byte-identical' if a == b else 'DIFFERENT'}")

    # 5. configs
    from training.experiment import config_hash
    hashes, conf_problems = {}, []
    for name, g in GROUPS.items():
        cfg = load_group_config(name)
        hashes[name] = config_hash(cfg)
        for k, v in approved_for(g["kind"]).items():
            if get(cfg, k) != v:
                conf_problems.append(f"{name}: {k} = {get(cfg, k)} != approved {v}")
        if cfg["experiment"]["protocol"] != EXPECTED_PROTOCOL[g["kind"]]:
            conf_problems.append(f"{name}: protocol {cfg['experiment']['protocol']}")
        if list(cfg["experiment"]["seeds"]) != SEEDS:
            conf_problems.append(f"{name}: seeds {cfg['experiment']['seeds']}")
    old = read_manifest(root)
    for name, h in ((old or {}).get("config_hashes") or {}).items():
        if hashes.get(name) != h:      # previously frozen groups must be unchanged; new groups are frozen now
            conf_problems.append(f"{name}: config hash differs from the hash frozen by an earlier pre-flight")
    record("config_conformance_and_hashes", not conf_problems,
           "; ".join(conf_problems) or "all settings as approved; hashes " +
           ", ".join(f"{k}={v[:16]}" for k, v in hashes.items()))

    # 6. checkpoint isolation
    iso, subtrees = [], {}
    for name in GROUPS:
        cfg = load_group_config(name)
        base = os.path.dirname(group_run_dir(cfg, SEEDS[0], root))
        subtrees[name] = base
        if os.path.isdir(base):
            for entry in sorted(os.listdir(base)):
                full = os.path.join(base, entry)
                if entry.endswith(".partial"):
                    iso.append(f"{rel(full)}: leftover .partial")
                elif entry.startswith("seed_") and entry[5:].isdigit():
                    mp = os.path.join(full, "metrics.json")
                    if not os.path.isfile(mp):
                        iso.append(f"{rel(full)}: incomplete run without metrics.json")
                    else:
                        import json
                        if json.load(open(mp, encoding="utf-8")).get("config_hash") != hashes[name]:
                            iso.append(f"{rel(full)}: completed run with a different config hash")
    paths = list(subtrees.values())
    if len(set(paths)) != len(paths):
        iso.append("two groups share an output subtree")
    norm = {n: os.path.normcase(os.path.normpath(p)) + os.sep for n, p in subtrees.items()}
    for a in GROUPS:
        for b in GROUPS:
            if a < b and (norm[a].startswith(norm[b]) or norm[b].startswith(norm[a])):
                iso.append(f"output subtrees of {a} and {b} overlap")
    if any("_smoke" in p for p in paths):
        iso.append("a target subtree lies inside experiments/_smoke")
    record("checkpoint_isolation", not iso, "; ".join(iso) or
           "target subtrees fresh or holding only completed frozen-hash runs; all group subtrees disjoint "
           "(clean / diagnostic / Group B): " + ", ".join(rel(p) for p in paths))

    # 7. environment
    import torch
    from utils.config import missing_paths
    env_problems = []
    cuda = torch.cuda.is_available()
    gpu_free = torch.cuda.mem_get_info()[0] / 2**30 if cuda else 0.0
    disk_free = shutil.disk_usage(ROOT).free / 2**30
    ram_free = free_ram_gb()
    if not cuda: env_problems.append("CUDA not available")
    if gpu_free < 1: env_problems.append(f"free GPU memory {gpu_free:.1f} GB < 1 GB")
    if disk_free < 5: env_problems.append(f"free disk {disk_free:.0f} GB < 5 GB")
    if ram_free < 3: env_problems.append(f"free RAM {ram_free:.1f} GB < 3 GB")
    for name in GROUPS:
        cfg = load_group_config(name)
        p = cfg["dataset"]["paths"]
        miss = missing_paths(cfg) + [k for k in ("hsi", "radar", "labels", "train_labels", "test_labels", "mft_dir")
                                     if k in p and p[k] and not os.path.exists(p[k])]
        if miss:
            env_problems.append(f"{name}: dataset paths unresolved {miss}")
    environment = {"python": platform.python_version(), "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name(0) if cuda else None,
                   "gpu_free_gb": round(gpu_free, 2), "disk_free_gb": round(disk_free, 1),
                   "ram_free_gb": round(ram_free, 1)}
    record("environment", not env_problems, "; ".join(env_problems) or
           f"GPU {environment['gpu']} ({gpu_free:.1f} GB free); disk {disk_free:.0f} GB; RAM {ram_free:.1f} GB; "
           "dataset paths resolve")

    passed = all(c["passed"] for c in checks)
    m = old or {"created": now(), "timeline": []}
    m.update({"git_commit": gs["head"], "uncommitted_files_sha256": untracked, "config_hashes": hashes,
              "seeds": SEEDS, "groups": {k: {**v, "output_subtree": rel(subtrees[k])} for k, v in GROUPS.items()},
              "environment": environment,
              "preflight": {"passed": passed, "time": now(), "checks": checks}})
    m.setdefault("preflight_history", []).append({"time": now(), "passed": passed, "git_commit": gs["head"]})
    write_manifest(root, m)
    print(f"\nPRE-FLIGHT {'PASSED' if passed else 'FAILED'}; manifest: {rel(os.path.join(root, 'campaign_manifest.json'))}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
