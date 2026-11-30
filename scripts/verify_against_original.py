"""Verify numerical equivalence with the ORIGINAL released UDFNet code (imported read-only; requires CUDA).

    python scripts/verify_against_original.py [--json results/equivalence_report.json]

Checks, per dataset (Trento / Augsburg / Berlin dimensions): identical parameter/buffer names and shapes, original
state_dict loads with strict=True, identical outputs (eval + train mode), gradients and BN running statistics;
identical training losses, gradients and History state over a batch sequence (incl. the NaN first batch); identical
MACs. Exit code 1 on any mismatch.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from utils import original_repo  # noqa: E402
from utils.equivalence import check_model, check_losses, check_macs  # noqa: E402

TOL = 0.0  # bit-identical expected (same ops, same device, deterministic cuDNN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA is required (the original code calls .cuda())."); sys.exit(2)
    if not original_repo.available():
        print(f"Original repository not found at {original_repo.original_repo_path()}"); sys.exit(2)

    ok, out = True, {}
    for name in ("trento", "augsburg", "berlin"):
        m = check_model(name)
        losses = check_losses(name)
        mo, mn = check_macs(name)
        out[name] = {"model": m, "losses": losses, "macs_orig": mo, "macs_ours": mn}
        model_ok = (m["param_names_shapes_equal"] and m["buffer_names_shapes_equal"] and
                    m["eval_max_abs_diff"] <= TOL and m["train_out_max_abs_diff"] <= TOL and
                    m["grad_max_abs_diff"] <= TOL and m["running_stats_max_abs_diff"] <= TOL)
        loss_ok = all(r["loss_diff"] <= TOL and r["grad_max_abs_diff"] <= TOL and r["history_diff"] <= TOL
                      and r["grads_finite"] for r in losses)
        first_nan = math.isnan(losses[0]["loss_orig"]) and math.isnan(losses[0]["loss_ours"])
        macs_ok = mo == mn
        ok &= model_ok and loss_ok and macs_ok
        print(f"[{name}] model: names/shapes={m['param_names_shapes_equal']}/{m['buffer_names_shapes_equal']} "
              f"eval|d|={m['eval_max_abs_diff']:.3g} train|d|={m['train_out_max_abs_diff']:.3g} "
              f"grad|d|={m['grad_max_abs_diff']:.3g} bn|d|={m['running_stats_max_abs_diff']:.3g} "
              f"alpha.grad is None={m['alpha_grad_is_none']} -> {'OK' if model_ok else 'FAIL'}")
        print(f"[{name}] losses over {len(losses)} batches: max loss|d|={max(r['loss_diff'] for r in losses):.3g} "
              f"max grad|d|={max(r['grad_max_abs_diff'] for r in losses):.3g} "
              f"history|d|={max(r['history_diff'] for r in losses):.3g} first-batch loss NaN in both={first_nan} "
              f"all grads finite={all(r['grads_finite'] for r in losses)} -> {'OK' if loss_ok else 'FAIL'}")
        print(f"[{name}] MACs orig={mo/1e6:.3f}M ours={mn/1e6:.3f}M -> {'OK' if macs_ok else 'FAIL'}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=float)
    print("ALL EQUIVALENT" if ok else "MISMATCH FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
