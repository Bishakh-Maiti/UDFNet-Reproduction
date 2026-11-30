"""UDFNet reproduction entry point.

    python main.py --config configs/trento.yaml [--seeds 430-439 | --seeds 430 431] [--set key=value ...]
                   [--output-root experiments] [--device cuda]

Builds the dataset bundle ONCE (deterministic; independent of the run seed) and runs one experiment per seed with
the released training protocol (training/trainer.py). Completed runs are skipped; interrupted runs restart from
scratch (training/experiment.py).
"""
import argparse
import sys

from datasets import build_datasets
from training.experiment import run_experiment
from utils.config import load_config


def parse_seeds(items, default):
    if not items:
        return list(default)
    out = []
    for it in items:
        if "-" in str(it):
            a, b = str(it).split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(it))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", nargs="*", default=None)
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seeds = parse_seeds(args.seeds, cfg["experiment"]["seeds"])
    device = args.device or cfg["train"].get("device", "cuda")
    print(f"[config] {cfg['dataset']['name']} / {cfg['experiment']['protocol']} | seeds {seeds} | device {device} | "
          f"max_epochs {cfg['train']['max_epochs']}")
    bundle = build_datasets(cfg)
    results = [run_experiment(cfg, bundle, s, root=args.output_root, device=device) for s in seeds]
    return results


if __name__ == "__main__":
    main(sys.argv[1:])
    sys.exit(0)
