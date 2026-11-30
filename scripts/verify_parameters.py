"""Parameter-count verification for UDFNet (Trento / Augsburg / Berlin).

Builds the model from each dataset config, prints a module-wise breakdown, and checks it EXACTLY against
(a) the counts measured on the original Netqmf (audit Sec. D / H.5) and (b) the closed-form expectation, and
against the paper's Table 9 at its reported precision (0.01 M). Also reports single-sample MACs at the configured
patch size next to the paper's Table 9 "FLOPs". Exit code 1 on any mismatch.

    python scripts/verify_parameters.py [--json results/parameter_verification.json]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model                                     # noqa: E402
from utils.config import load_config, REPO_ROOT                     # noqa: E402
from utils.parameter_count import (EXPECTED_TOTAL, EXPECTED_BUFFERS, LAYER_BLOCKS, PAPER_TABLE9_PARAMS_M,  # noqa
                                   PAPER_TABLE9_FLOPS_M, count_parameters, module_breakdown,
                                   expected_breakdown, count_macs)

DATASETS = ["trento", "augsburg", "berlin"]


def verify(name):
    cfg = load_config(os.path.join(REPO_ROOT, "configs", f"{name}.yaml"))
    d = cfg["dataset"]
    model = build_model(d, cfg["model"])
    counts = count_parameters(model)
    got = module_breakdown(model)
    exp = expected_breakdown(d["hsi_bands"], d["radar_bands"], d["num_classes"], cfg["model"]["hidden_size"])
    problems = []
    for k, v in exp.items():
        if k == "total":
            continue
        if got.get(k) != v:
            problems.append(f"module {k}: got {got.get(k)} expected {v}")
    for k, v in LAYER_BLOCKS.items():
        if got.get(k) != v:
            problems.append(f"{k}: got {got.get(k)} expected {v}")
    if counts["total"] != EXPECTED_TOTAL[name]:
        problems.append(f"total {counts['total']} != original {EXPECTED_TOTAL[name]}")
    if counts["total"] != exp["total"]:
        problems.append(f"total {counts['total']} != closed form {exp['total']}")
    if counts["trainable"] != counts["total"]:
        problems.append("trainable != total")
    if counts["buffers"] != EXPECTED_BUFFERS:
        problems.append(f"buffers {counts['buffers']} != {EXPECTED_BUFFERS}")
    if counts["unique_tensors"] != counts["num_tensors"]:
        problems.append("a parameter tensor is registered more than once")
    if round(counts["total"] / 1e6, 2) != PAPER_TABLE9_PARAMS_M[name]:
        problems.append(f"{counts['total']/1e6:.4f}M does not round to paper {PAPER_TABLE9_PARAMS_M[name]}M")
    macs = count_macs(model, d["hsi_bands"], d["radar_bands"], d["patch_size"])
    return {"dataset": name, "dims": [d["hsi_bands"], d["radar_bands"], d["num_classes"]],
            "counts": counts, "breakdown": dict(got), "expected_breakdown": dict(exp),
            "paper_params_M": PAPER_TABLE9_PARAMS_M[name], "macs_M": macs / 1e6,
            "paper_flops_M": PAPER_TABLE9_FLOPS_M[name], "patch_size": d["patch_size"], "problems": problems}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="optional path to write the results as JSON")
    args = ap.parse_args()
    results = [verify(n) for n in DATASETS]

    keys = ["conv_00", "conv_11", "conv1", "bn1", "layer", "layer.0", "layer.1", "ccnet", "Attention", "SCConv",
            "classifier", "alpha"]
    print(f"{'module':<12}" + "".join(f"{r['dataset']:>14}" for r in results))
    for k in keys:
        print(f"{k:<12}" + "".join(f"{r['breakdown'].get(k, 0):>14,}" for r in results))
    print("-" * (12 + 14 * len(results)))
    print(f"{'TOTAL':<12}" + "".join(f"{r['counts']['total']:>14,}" for r in results))
    print(f"{'trainable':<12}" + "".join(f"{r['counts']['trainable']:>14,}" for r in results))
    print(f"{'buffers':<12}" + "".join(f"{r['counts']['buffers']:>14,}" for r in results))
    print(f"{'paper (M)':<12}" + "".join(f"{r['paper_params_M']:>14}" for r in results))
    print(f"{'MACs (M)':<12}" + "".join(f"{r['macs_M']:>14.2f}" for r in results))
    print(f"{'paper FLOPs':<12}" + "".join(f"{r['paper_flops_M']:>14}" for r in results))
    ok = True
    for r in results:
        status = "OK" if not r["problems"] else "FAIL: " + "; ".join(r["problems"])
        ok &= not r["problems"]
        print(f"[{r['dataset']}] {status}")
    print("Note: MACs differ from the paper's 'FLOPs' by a constant ~0.60M on all datasets (counter convention; "
          "see docs/PHASE1_AUDIT.md Sec. D). Parameter counts are exact.")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
