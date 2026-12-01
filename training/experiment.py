"""One experiment run = one (dataset, protocol, seed). Spec: docs/PHASE4A_TRAINING_AUDIT.md Sec. 3 and 5.

Directory layout (git-ignored): ``<output_root>/<dataset>/<protocol>/seed_<n>/``
  config_resolved.yaml   resolved config, local file paths redacted
  train_log.csv          one row per epoch
  checkpoint.pt          last epoch (overwritten every epoch, as released); the EVALUATED model in Group B
  model_best.pt          best fused validation accuracy (as released); the evaluated model in Group A;
                         not written in Group B (``train.checkpoint_selection: final_epoch``)
  predictions_<set>.npz  coords, y_true, fused / HSI-only / radar-only predictions per evaluation set
  metrics.json           written LAST, atomically: the run-completion marker

Failure recovery (Phase 4A decision 1): a run is executed in ``seed_<n>.partial/`` and renamed to ``seed_<n>/`` only
after ``metrics.json`` is written. A completed run whose stored config hash matches is skipped. An interrupted run
(left-over ``.partial``) or a completed run with a different config hash is renamed aside (``.failed-<k>`` /
``.stale-<k>``, never deleted) and the run restarts from scratch. The released lossy resume is not used.

The trainer receives only the training and validation datasets; evaluation sets are used only after training, on the
best-validation checkpoint (Group A, default) or on the final-epoch checkpoint (Group B,
``train.checkpoint_selection: final_epoch``; docs/PHASE4C_EXECUTION_PLAN.md Sec. 13).
"""
import copy
import hashlib
import json
import os
import platform
import time

import numpy as np
import sklearn
import torch
import yaml

from models import build_model
from training.evaluation import evaluate, save_predictions
from training.trainer import train_from_scratch
from utils.checkpoint import load_checkpoint
from utils.metrics import to_paper_units

FILE_PATH_KEYS = ("hsi", "radar", "labels", "train_labels", "test_labels", "mft_dir")


def redacted_config(cfg):
    c = copy.deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")})
    for k in FILE_PATH_KEYS:
        if k in c.get("dataset", {}).get("paths", {}):
            c["dataset"]["paths"][k] = "<local>"
    return c


def config_hash(cfg):
    """Hash of everything that determines a run's result (local paths and the list of seeds excluded)."""
    c = redacted_config(cfg)
    c.get("experiment", {}).pop("seeds", None)
    return hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()


def run_dir(cfg, seed, root=None):
    e = cfg["experiment"]
    return os.path.join(root or e["output_root"], cfg["dataset"]["name"], e["protocol"], f"seed_{seed}")


def evaluation_sets(bundle):
    if bundle.test is not None:
        return {"test": bundle.test}
    return {k: bundle.extra[k] for k in ("test_fixed", "eval_all_labelled")}


def _aside(path, tag):
    k = 1
    while os.path.exists(f"{path}.{tag}-{k}"):
        k += 1
    os.rename(path, f"{path}.{tag}-{k}")
    return f"{path}.{tag}-{k}"


def environment_info():
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "sklearn": sklearn.__version__, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def run_experiment(cfg, bundle, seed, root=None, device="cuda", log=print):
    final = run_dir(cfg, seed, root)
    partial = final + ".partial"
    h = config_hash(cfg)
    mpath = os.path.join(final, "metrics.json")
    if os.path.isfile(mpath):
        with open(mpath, encoding="utf-8") as f:
            done = json.load(f)
        if done.get("config_hash") == h:
            log(f"[skip] {final}: completed run with matching config")
            return done
        log(f"[stale] {final}: config changed -> moved to {_aside(final, 'stale')}")
    elif os.path.isdir(final):
        log(f"[stale] {final}: no completion marker -> moved to {_aside(final, 'stale')}")
    if os.path.isdir(partial):
        log(f"[restart] interrupted run moved to {_aside(partial, 'failed')}; restarting from scratch")
    os.makedirs(partial)
    with open(os.path.join(partial, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(redacted_config(cfg), f, sort_keys=True)

    d, tcfg = cfg["dataset"], cfg["train"]
    t0 = time.perf_counter()
    out = train_from_scratch(seed, bundle.train, bundle.val, lambda: build_model(d, cfg["model"]), tcfg, device,
                             partial)
    train_time = time.perf_counter() - t0
    model = out.model
    if tcfg.get("checkpoint_selection", "best_val") == "final_epoch":
        ck = load_checkpoint(model, os.path.join(partial, "checkpoint.pt"), map_location=device)
        if ck["epoch"] != out.result["epochs_run"] or os.path.exists(os.path.join(partial, "model_best.pt")):
            raise RuntimeError("final-epoch evaluation: checkpoint.pt is not the last epoch, or model_best.pt exists")
    else:
        load_checkpoint(model, os.path.join(partial, "model_best.pt"), map_location=device)
    model.eval()

    evals, t1 = {}, time.perf_counter()
    for name, ds in evaluation_sets(bundle).items():
        pred, m = evaluate(model, ds, cfg["eval"]["batch_size"], device, int(d["num_classes"]))
        save_predictions(os.path.join(partial, f"predictions_{name}.npz"), pred)
        m["paper_units"] = to_paper_units(m)
        evals[name] = m
    eval_time = time.perf_counter() - t1

    result = dict(out.result)
    result.pop("epoch_log", None)
    metrics = {
        "dataset": d["name"], "protocol": cfg["experiment"]["protocol"], "seed": seed,
        "aug_seed": d["augmentation"]["aug_seed"], "config_hash": h,
        "training": result, "evaluation": evals,
        "headline_set": "test" if bundle.test is not None else None,
        "timing_seconds": {"train": train_time, "evaluation": eval_time,
                           "note": "informational only; hardware differs from the paper's"},
        "preprocessing": bundle.info.get("preprocessing"),
        "test_mask_sha256": bundle.info.get("test_mask_sha256"),
        "dataset_sizes": bundle.info.get("sizes"),
        "environment": environment_info(),
    }
    tmp = os.path.join(partial, "metrics.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True, default=float)
    os.replace(tmp, os.path.join(partial, "metrics.json"))
    os.rename(partial, final)
    log(f"[done] {final}: epochs {result['epochs_run']} (best {result['best_epoch']}, {result['stop_reason']}) | "
        + " | ".join(f"{k}: OA {100*v['OA']:.2f} AA {100*v['AA']:.2f} K {100*v['Kappa']:.2f}" for k, v in evals.items()))
    return metrics
