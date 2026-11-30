"""Phase 4B real-data smoke test: ONE epoch per dataset (clean protocol) and for the Trento diagnostic, through the
full experiment path (training/experiment.run_experiment), plus a gradient-flow check. Not an experiment: results
of 1-epoch models are meaningless as accuracies.

    python scripts/smoke_test.py [--configs trento augsburg berlin trento_repo_protocol] [--seed 430]

Outputs go to experiments/_smoke/run_<k>/ (git-ignored). Prints a summary; writes nothing else.
"""
import argparse
import gc
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from datasets import build_datasets  # noqa: E402
from models import build_model  # noqa: E402
from training import experiment as EXP  # noqa: E402
from training.losses import History, train_loss  # noqa: E402
from training.evaluation import predict  # noqa: E402
from utils.checkpoint import load_checkpoint  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.metrics import classification_metrics  # noqa: E402
from utils.seed import set_seed  # noqa: E402


def gradient_flow(cfg, bundle, seed, device):
    """Batches 1..4 of a fresh seeded model (one optimizer step after batch 3, as released): which parameters have a
    gradient, whether it is finite, and whether it is non-zero -- at batch 1 and at batch 4 (after the first step)."""
    set_seed(seed)
    loader = DataLoader(bundle.train, batch_size=64, shuffle=True)
    model = build_model(cfg["dataset"], cfg["model"])
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    model.to(device).train()
    p0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    hh, sh = History(len(bundle.train)), History(len(bundle.train))
    report = {}
    opt.zero_grad()
    for b, batch in enumerate(loader, start=1):
        out = model(batch["HSI"].to(device), batch["SAR"].to(device))
        loss, _ = train_loss(model, out, (batch["labels"] - 1).to(device), batch["indexes"], hh, sh)
        (loss / 3).backward()
        if b in (1, 4):
            none = [n for n, p in model.named_parameters() if p.grad is None]
            nonfin = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            zero = [n for n, p in model.named_parameters() if p.grad is not None and float(p.grad.abs().max()) == 0.0]
            report[f"batch{b}"] = {"loss_finite": bool(torch.isfinite(loss)), "params_without_grad": none,
                                   "params_nonfinite_grad": nonfin, "params_all_zero_grad": zero}
        if b % 3 == 0:
            opt.step(); opt.zero_grad()
        if b == 4:
            break
    changed = sum(not torch.equal(p0[n], p.detach()) for n, p in model.named_parameters())
    report["params_changed_by_first_step"] = f"{changed}/{len(p0)}"
    return report


def smoke(cfg_name, seed, root, device):
    cfg = load_config(os.path.join(ROOT, "configs", cfg_name + ".yaml"), [f"train.max_epochs=1"])
    bundle = build_datasets(cfg, log=lambda *a: None)
    rep = {"config": cfg_name, "gradient_flow": gradient_flow(cfg, bundle, seed, device)}
    m = EXP.run_experiment(cfg, bundle, seed, root=root, device=device, log=lambda *a: None)
    d = EXP.run_dir(cfg, seed, root)
    t = m["training"]
    rep["training"] = {k: t[k] for k in ("epochs_run", "best_epoch", "stop_reason", "lr_reductions", "final_lr",
                                         "global_step", "n_nonfinite_batch_losses_total")}
    rep["timing_seconds"] = {k: round(v, 1) for k, v in m["timing_seconds"].items() if k != "note"}
    # re-verify from files: metrics recomputed from predictions; best checkpoint reproduces predictions
    K = int(cfg["dataset"]["num_classes"])
    fresh = build_model(cfg["dataset"], cfg["model"]).to(device)
    load_checkpoint(fresh, os.path.join(d, "model_best.pt"), map_location=device)
    checks = {}
    for name, ev in m["evaluation"].items():
        p = np.load(os.path.join(d, f"predictions_{name}.npz"))
        re = classification_metrics(p["y_true"], p["y_pred"], K)
        ds = EXP.evaluation_sets(bundle)[name]
        sub = type(ds).__new__(type(ds)); sub.__dict__.update(ds.__dict__)
        sub.coords, sub.pixel_labels = ds.coords[:2000], ds.pixel_labels[:2000]      # first 2,000 pixels
        again = predict(fresh, sub, 200, device)
        checks[name] = {"n": ev["n"], "covers_set": ev["n"] == len(ds),
                        "metrics_recomputed_identical": re["OA"] == ev["OA"] and re["Kappa"] == ev["Kappa"]
                        and re["confusion_matrix"] == ev["confusion_matrix"],
                        "best_ckpt_reproduces_predictions_first_2000": bool(np.array_equal(again["y_pred"], p["y_pred"][:2000])),
                        "OA_after_1_epoch_meaningless": round(100 * ev["OA"], 2)}
    rep["evaluation_checks"] = checks
    rep["files"] = sorted(os.listdir(d))
    del bundle; gc.collect(); torch.cuda.empty_cache()
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["trento", "augsburg", "berlin", "trento_repo_protocol"])
    ap.add_argument("--seed", type=int, default=430)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    base = os.path.join(ROOT, "experiments", "_smoke")
    k = 1
    while os.path.exists(os.path.join(base, f"run_{k}")):
        k += 1
    root = os.path.join(base, f"run_{k}")
    out = [smoke(c, args.seed, root, args.device) for c in args.configs]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
