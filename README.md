# UDFNet reproduction (Trento · Augsburg · Berlin)

Faithful reproduction of **"Uncertainty-Aware Dynamic Fusion Network with Criss-Cross Attention for Multimodal
Remote Sensing Land Cover Classification"** (Wang et al., *Information Fusion* 123, 2025, 103249), using a single
codebase for all three datasets. It is a reproduction, not a redesign: the model is the authors' released
architecture, verified bit-identical to their code.

The original repository (`../UDFNet-Original`, read-only) is used only for read-only equivalence tests.

## Status

| Phase | Content | Status |
|---|---|---|
| 1 | Audit and specification (`docs/PHASE1_AUDIT.md`) | approved |
| 2 | Architecture, parameter-count and equivalence verification | **done** |
| 3 | Dataset pipelines (fixed splits, Trento split recovery, validation checks; `docs/PHASE3A_DATASET_SPEC.md`) | **done** |
| 4 | Training and evaluation pipeline (`docs/PHASE4A_TRAINING_AUDIT.md`, `docs/PHASE4B_SMOKE_TEST_REPORT.md`) | **implemented** (4B; under review) |
| 5 | Benchmark reproduction (10 seeds × 3 datasets) | **Trento Group A done** (clean + diagnostic: `results/trento_campaign_report.md`); **Trento Group B implemented and tested, not yet run** (see below); Augsburg / Berlin pending |

### Group B (secondary analysis, Trento only so far)

Group B follows the paper's Algorithm 1 training length. It trains for exactly 500 epochs at a constant LR of 1e-4,
with no LR scheduler, no early stopping and no best-validation checkpoint selection, and it evaluates the final-epoch
model. Everything else is identical to Group A clean: data, fixed split, augmentation, model, losses, optimiser,
gradient accumulation and seeds 430–439. Specification: `docs/PHASE4C_EXECUTION_PLAN.md` §13 (implementation status
in §13.9).

* Config: `configs/secondary/trento_500ep.yaml`. It inherits `configs/trento.yaml` and overrides only four keys:
  `experiment.output_root`, `train.early_stop_patience: null`, `train.lr_scheduler.type: none` and
  `train.checkpoint_selection: final_epoch`.
* Outputs: `experiments/secondary_500ep/trento/fixed_split/seed_<n>/`. Summaries go to
  `results/secondary_500ep/trento_summary.json` and `results/comparison_secondary_500ep.md`. They are never mixed
  with Group A.
* Group B is a secondary analysis. It never replaces, selects or adjusts the Group A headline results.
* Launch, after a passed pre-flight: `python scripts/run_campaign.py --blocks trento_500ep`. **Always pass
  `--blocks`.** Without it the runner executes every defined group, including Augsburg and Berlin.

## Setup

```
pip install -r requirements.txt
cp configs/local_paths.example.yaml configs/local_paths.yaml   # then edit the dataset file locations
```

The tracked configs hold every setting except machine-specific file locations, which are `null`.
`configs/local_paths.yaml` is git-ignored and supplies the file locations. The `UDFNET_LOCAL_PATHS` environment
variable can point to a different file. `--set dataset.paths.<key>=<path>` overrides both.

## Verified so far

```
python scripts/verify_parameters.py          # exact counts: 931,514 / 947,003 / 955,324
python scripts/verify_against_original.py    # bit-identical to the original Netqmf (needs CUDA)
python scripts/inspect_datasets.py           # dataset shapes, counts, leakage and determinism checks
python scripts/smoke_test.py                 # 1-epoch real-data smoke runs (outputs in experiments/_smoke/)
python -m pytest tests -q

# experiments (Phase 5; not yet launched)
python main.py --config configs/trento.yaml --seeds 430-439
```

| | Trento | Augsburg | Berlin |
|---|---|---|---|
| Parameters (ours = original) | 931,514 | 947,003 | 955,324 |
| Paper, Table 9 | 0.93 M | 0.95 M | 0.96 M |
| MACs at patch 11 (ours = original) | 125.68 M | 127.54 M | 128.53 M |
| Paper "FLOPs", Table 9 | 126.28 M | 128.14 M | 129.14 M |

## Layout

```
configs/    per-dataset YAML (+ trento_repo_protocol.yaml diagnostic; secondary/trento_500ep.yaml Group B)
models/     fep.py · criss_cross_attention.py · calibration.py · classification_head.py · fusion.py · udfnet.py
datasets/   preprocessing · augmentation (lazy, exact) · base (patch datasets) · trento/augsburg/berlin loaders ·
            trento_split (MFT coordinate recovery) · repo_protocol (Trento diagnostic) · validation · dataset_registry
training/   losses.py (CE×3 + ranking loss + optional AsyFFNet L1) · optimizer · trainer (released loop) ·
            evaluation · experiment (per-run outputs, restart-from-scratch recovery)
main.py     entry point (one dataset bundle, one run per seed)
utils/      config · parameter_count · original_repo (read-only loader) · equivalence
scripts/    verify_parameters.py · verify_against_original.py
tests/      pytest suite
docs/       PHASE1_AUDIT · DEVIATIONS · PAPER_INCONSISTENCIES · published_results.yaml
```

## Key documents

* `docs/PHASE1_AUDIT.md`: the paper and code audit, plus the approved decisions.
* `docs/DEVIATIONS.md`: every inference, preserved quirk and implementation-only change.
* `docs/PAPER_INCONSISTENCIES.md`: inconsistencies within the paper (never used as targets).
