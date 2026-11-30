# Trento reproduction campaign: results report

Generated from saved campaign outputs only (`results/*summary.json`, per-run `metrics.json` / `train_log.csv`, `experiments/campaign_manifest.json`, `results/validation_report_trento.json`). Std = sample std (ddof = 1) over 10 runs. Kappa is reported ×100. Paper reference: UDFNet column of Table 8 (`docs/published_results.yaml`).

Code: commit `65bed941ca2b` plus the uncommitted Phase 4C campaign tools (SHA-256 recorded in the manifest). Frozen config hashes: clean `39c27a76bd4da2b8`, diagnostic `21b8266f5bf49a4f`.

## Report A: Group A clean (primary headline; released-code training on the fixed Table-4 split)

10 of 10 runs complete (seeds 430–439); evaluation on the 29,395 fixed test pixels; checkpoint = first epoch with the maximum fused validation accuracy (released rule).

| Seed | OA (%) | AA (%) | Kappa (×100) | 1. Apple Trees | 2. Buildings | 3. Ground | 4. Wood | 5. Vineyard | 6. Roads | Best val epoch | Stop epoch | Best val fused acc | Train (s) | Eval (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 430 | 95.70 | 94.23 | 94.27 | 99.33 | 99.64 | 94.39 | 94.49 | 99.62 | 77.88 | 6 | 26 | 100.00 | 91 | 8 |
| 431 | 97.72 | 96.88 | 96.96 | 99.33 | 98.52 | 96.26 | 99.24 | 97.92 | 90.01 | 6 | 26 | 100.00 | 103 | 7 |
| 432 | 97.77 | 96.89 | 97.02 | 99.54 | 97.95 | 94.65 | 97.44 | 98.91 | 92.86 | 6 | 26 | 100.00 | 100 | 7 |
| 433 | 96.79 | 95.66 | 95.71 | 99.69 | 99.68 | 98.66 | 96.98 | 99.93 | 79.00 | 7 | 27 | 100.00 | 101 | 7 |
| 434 | 94.58 | 94.11 | 92.80 | 99.85 | 99.86 | 96.52 | 90.44 | 99.43 | 78.54 | 6 | 26 | 100.00 | 88 | 8 |
| 435 | 96.48 | 95.24 | 95.30 | 99.46 | 99.46 | 96.79 | 95.87 | 99.96 | 79.91 | 7 | 27 | 100.00 | 101 | 7 |
| 436 | 98.20 | 96.58 | 97.59 | 99.13 | 99.39 | 92.25 | 98.37 | 99.88 | 90.47 | 8 | 28 | 100.00 | 106 | 7 |
| 437 | 97.43 | 96.30 | 96.56 | 99.95 | 99.75 | 95.45 | 98.23 | 98.69 | 85.71 | 5 | 25 | 100.00 | 94 | 7 |
| 438 | 98.01 | 96.03 | 97.33 | 99.00 | 98.24 | 90.91 | 98.83 | 99.59 | 89.61 | 5 | 25 | 100.00 | 95 | 8 |
| 439 | 97.91 | 96.98 | 97.20 | 97.72 | 97.98 | 98.93 | 98.76 | 99.94 | 88.56 | 6 | 26 | 100.00 | 98 | 7 |

| | OA (%) | AA (%) | Kappa (×100) | 1. Apple Trees | 2. Buildings | 3. Ground | 4. Wood | 5. Vineyard | 6. Roads |
|---|---|---|---|---|---|---|---|---|---|
| **mean ± std** | **97.06 ± 1.18** | **95.89 ± 1.07** | **96.07 ± 1.56** | 99.30 ± 0.63 | 99.05 ± 0.78 | 95.48 ± 2.55 | 96.87 ± 2.70 | 99.39 ± 0.68 | 85.26 ± 5.82 |
| min – max | 94.58 – 98.20 | 94.11 – 96.98 | 92.80 – 97.59 | 97.72 – 99.95 | 97.95 – 99.86 | 90.91 – 98.93 | 90.44 – 99.24 | 97.92 – 99.96 | 77.88 – 92.86 |

* Best seed (by OA): **436** (98.20); worst seed: **434** (94.58).
* Best validation epoch: mean 6.2 (range 5–8); stop (early-stopping) epoch: mean 26.2 (range 25–28); stop reasons {'early_stop': 10, 'max_epochs': 0}; LR reductions 0.
* HSI-only OA 95.54 ± 1.32 %, radar-only OA 84.10 ± 3.62 % (same checkpoints).
* Runtime (informational; RTX 4060 Laptop): training 98 s per run (total 16.3 min), evaluation 7 s per run (total 1.2 min).

## Report B: Group A DIAGNOSTIC: released-code augment-then-split protocol (NOT a headline result)

**Diagnostic only, affected by data leakage.** The released protocol augments all labelled pixels and then splits the augmented samples randomly, so augmented copies of the same original pixel appear in both training/validation and the released test pool. Per `results/dataset_report.json`, 2,356 distinct pixels feed training/validation, and 2,239 of them are fixed Table-4 test pixels. These numbers are never combined with Report A.

### B.1 On the fixed Table-4 test pixels (29,395)

| Seed | OA (%) | AA (%) | Kappa (×100) | 1. Apple Trees | 2. Buildings | 3. Ground | 4. Wood | 5. Vineyard | 6. Roads | Best val epoch | Stop epoch | Best val fused acc | Train (s) | Eval (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 430 | 99.48 | 98.95 | 99.30 | 99.74 | 96.22 | 98.66 | 99.92 | 99.99 | 99.18 | 15 | 35 | 99.59 | 129 | 14 |
| 431 | 99.35 | 98.96 | 99.12 | 99.21 | 98.42 | 99.73 | 99.96 | 99.96 | 96.46 | 9 | 29 | 99.59 | 107 | 13 |
| 432 | 99.34 | 99.09 | 99.12 | 98.82 | 99.35 | 100.00 | 99.70 | 99.97 | 96.72 | 10 | 30 | 99.59 | 109 | 14 |
| 433 | 99.80 | 99.70 | 99.73 | 99.95 | 99.57 | 100.00 | 99.99 | 99.95 | 98.72 | 26 | 46 | 99.80 | 170 | 14 |
| 434 | 99.68 | 99.41 | 99.57 | 99.31 | 99.06 | 99.20 | 99.97 | 99.96 | 98.95 | 28 | 48 | 99.59 | 176 | 14 |
| 435 | 99.47 | 99.20 | 99.29 | 98.85 | 99.75 | 100.00 | 100.00 | 99.99 | 96.63 | 19 | 39 | 99.59 | 144 | 14 |
| 436 | 99.57 | 99.33 | 99.42 | 99.44 | 98.85 | 100.00 | 100.00 | 99.96 | 97.74 | 12 | 32 | 99.59 | 117 | 14 |
| 437 | 99.65 | 99.44 | 99.53 | 99.87 | 98.96 | 100.00 | 99.99 | 99.98 | 97.84 | 14 | 34 | 99.59 | 124 | 14 |
| 438 | 99.69 | 99.52 | 99.58 | 99.64 | 99.10 | 100.00 | 100.00 | 99.94 | 98.46 | 14 | 34 | 99.59 | 124 | 14 |
| 439 | 99.60 | 99.44 | 99.46 | 99.33 | 99.14 | 100.00 | 99.99 | 99.84 | 98.33 | 15 | 35 | 99.80 | 128 | 14 |

| | OA (%) | AA (%) | Kappa (×100) | 1. Apple Trees | 2. Buildings | 3. Ground | 4. Wood | 5. Vineyard | 6. Roads |
|---|---|---|---|---|---|---|---|---|---|
| **mean ± std** | **99.56 ± 0.15** | **99.30 ± 0.25** | **99.41 ± 0.20** | 99.42 ± 0.39 | 98.84 ± 0.99 | 99.76 ± 0.46 | 99.95 ± 0.09 | 99.95 ± 0.04 | 97.90 ± 1.00 |
| min – max | 99.34 – 99.80 | 98.95 – 99.70 | 99.12 – 99.73 | 98.82 – 99.95 | 96.22 – 99.75 | 98.66 – 100.00 | 99.70 – 100.00 | 99.84 – 99.99 | 96.46 – 99.18 |

* Best seed (by OA): **433** (99.80); worst seed: **432** (99.34).
* Best validation epoch: mean 16.2 (range 9–28); stop (early-stopping) epoch: mean 36.2 (range 29–48); stop reasons {'early_stop': 10, 'max_epochs': 0}; LR reductions 0.
* HSI-only OA 99.03 ± 0.55 %, radar-only OA 92.58 ± 3.75 % (same checkpoints).
* Runtime (informational; RTX 4060 Laptop): training 133 s per run (total 22.1 min), evaluation 14 s per run (total 2.3 min).

### B.2 On all labelled pixels, as the released `mainqmf` scores them (30,214)

OA 99.56 ± 0.16 %, AA 99.15 ± 0.36 %, Kappa 99.41 ± 0.21; per class: Apple Trees 99.43 ± 0.38, Buildings 98.89 ± 0.95, Ground 98.71 ± 1.04, Wood 99.95 ± 0.09, Vineyard 99.96 ± 0.04, Roads 97.98 ± 0.96.

## Report C: Group B (500 epochs, final-epoch model, constant LR): NOT RUN

Group B was **not executed** because its implementation does not exist yet (verified before the campaign; see `docs/PHASE4C_EXECUTION_PLAN.md` §13). Missing:
* `training/optimizer.py`: no `lr_scheduler.type: none` (raises `ValueError`).
* `training/trainer.py`: early stopping cannot be disabled (`int(None)` → `TypeError`); no `checkpoint_selection` option.
* `training/experiment.py`: always evaluates `model_best.pt`; no final-epoch evaluation.
* `configs/secondary/*_500ep.yaml`: absent.
* Campaign tools: no Group B groups, halt conditions, frozen hashes or A/B cross-check; no Group B tests.

## Report D: combined comparison with the paper (Trento, Table 8)

Differences are reproduced − published (percentage points; Kappa ×100 points). The diagnostic column uses the fixed Table-4 test pixels. A difference alone is not a reproduction verdict.

| Metric | Paper | Group A clean | Δ clean − paper | Group A diagnostic | Δ diagnostic − paper | Group B | Δ B − paper |
|---|---|---|---|---|---|---|---|
| OA (%) | 99.76 ± 0.09 | 97.06 ± 1.18 | -2.70 | 99.56 ± 0.15 | -0.20 | not run | — |
| AA (%) | 99.58 ± 0.15 | 95.89 ± 1.07 | -3.69 | 99.30 ± 0.25 | -0.28 | not run | — |
| Kappa (×100) | 99.69 ± 0.11 | 96.07 ± 1.56 | -3.62 | 99.41 ± 0.20 | -0.28 | not run | — |

**Per-class accuracy (%)**

| Class | Paper | Group A clean | Δ clean − paper | Group A diagnostic | Δ diagnostic − paper |
|---|---|---|---|---|---|
| 1. Apple Trees | 99.73 | 99.30 ± 0.63 | -0.43 | 99.42 ± 0.39 | -0.31 |
| 2. Buildings | 99.02 | 99.05 ± 0.78 | +0.03 | 98.84 ± 0.99 | -0.18 |
| 3. Ground | 99.53 | 95.48 ± 2.55 | -4.05 | 99.76 ± 0.46 | +0.23 |
| 4. Wood | 100.00 | 96.87 ± 2.70 | -3.13 | 99.95 ± 0.09 | -0.05 |
| 5. Vineyard | 99.95 | 99.39 ± 0.68 | -0.56 | 99.95 ± 0.04 | +0.00 |
| 6. Roads | 99.18 | 85.26 ± 5.82 | -13.92 | 97.90 ± 1.00 | -1.28 |

Note: the paper does not state its std convention; ours is ddof = 1.

## Independent validation (`results/validation_report_trento.json`)

Overall: **ALL PASSED** (140 checks passed, 0 failed).

| Check | Passed | Failed |
|---|---|---|
| inventory | 2 | 0 |
| mask_identity | 2 | 0 |
| hash | 20 | 0 |
| metrics | 30 | 0 |
| coverage | 30 | 0 |
| checkpoint | 30 | 0 |
| training_log | 20 | 0 |
| aggregation | 2 | 0 |
| separation | 2 | 0 |
| bitwise_rerun | 2 | 0 |

## Measured validation behaviour

| Seed | Clean: max val fused acc / first epoch reached | Diagnostic: max val fused acc / first epoch reached |
|---|---|---|
| 430 | 100.00 % / 6 | 99.59 % / 15 |
| 431 | 100.00 % / 6 | 99.59 % / 9 |
| 432 | 100.00 % / 6 | 99.59 % / 10 |
| 433 | 100.00 % / 7 | 99.80 % / 26 |
| 434 | 100.00 % / 6 | 99.59 % / 28 |
| 435 | 100.00 % / 7 | 99.59 % / 19 |
| 436 | 100.00 % / 8 | 99.59 % / 12 |
| 437 | 100.00 % / 5 | 99.59 % / 14 |
| 438 | 100.00 % / 5 | 99.59 % / 14 |
| 439 | 100.00 % / 6 | 99.80 % / 15 |

## Interpretation

Labels: **[measured]** = read directly from the saved outputs; **[hypothesis]** = a possible explanation that these runs do not test.

**1. Does the released (diagnostic) split behaviour score higher than the clean split?**
* [measured] Yes, for every seed: diagnostic OA on the fixed test pixels exceeds clean OA in 10/10 paired seeds. The lowest diagnostic OA (99.34) is above the highest clean OA (98.20).

**2. How large is the difference?**
* [measured] Diagnostic − clean (means): OA +2.50, AA +3.41, Kappa +3.34.
* [measured] Paired by seed, OA difference: mean +2.50, range +1.37 to +5.10.
* [measured] Spread across seeds: OA std 1.18 (clean) vs 0.15 (diagnostic).
* [measured] Largest per-class gains (diagnostic − clean): Roads +12.65, Ground +4.28, Wood +3.09.
* [measured] The two protocols differ in two respects at once:
  * leakage: 2,239 fixed test pixels have augmented copies in diagnostic training/validation;
  * effective training length: diagnostic validation never reaches 100% (max 99.59–99.80 %), so its best epochs are 9–28 against 5–8 for clean, where validation reaches 100% in all 10 runs and freezes selection under the released strict-`>` rule.
* [hypothesis] Both factors may contribute to the higher diagnostic scores. These runs do not separate their contributions.

**3. Does full 500-epoch training improve or reduce performance compared with Group A?**
* Not answerable: Group B was not run (implementation missing; Report C).

**4. Does the final-epoch model perform differently from the best-validation checkpoint?**
* Not answerable from Group B, which was not run.
* [measured] In Group A clean, the evaluated checkpoint is from epoch 5–8 while training continued to epoch 25–28, with training loss still falling. The last-epoch checkpoints (`checkpoint.pt`) are kept but were **not** evaluated on the test set, because that is not part of the approved protocol.

**5. Which classes perform poorly?**
* [measured] Clean: Roads 85.26 ± 5.82 (range 77.88–92.86), Ground 95.48 ± 2.55, Wood 96.87 ± 2.70.
* [measured] Largest confusions, summed over the 10 clean runs (true → predicted): Roads → Buildings 3,801 (12.5 % of Roads test samples); Wood → Buildings 2,553 (2.8 % of Wood test samples); Roads → Ground 632 (2.1 % of Roads test samples); Vineyard → Apple Trees 582 (0.6 % of Vineyard test samples).
* [measured] Diagnostic: Roads is again the lowest (97.90 ± 1.00).

**6. How close are the results to the paper's OA, AA and Kappa?**
* [measured] Clean: OA -2.70, AA -3.69, Kappa -3.62. The paper's mean lies outside the 95% CI of our mean for all three.
* [measured] Diagnostic: OA -0.20, AA -0.28, Kappa -0.28.
* Neither group reproduces Table 8 within the paper's reported std. The diagnostic is much closer, but it is a leakage-affected protocol and not a valid reproduction of a clean evaluation.

**7. Are the differences consistent across the 10 seeds?**
* [measured] Clean OA is below the paper's 99.76 in 10/10 seeds (range 94.58–98.20).
* [measured] Diagnostic OA is below the paper's mean in 9/10 seeds (range 99.34–99.80).
* [measured] Roads is the lowest class in clean runs in 10/10 seeds.

**8. Unresolved implementation-versus-paper discrepancies**
* Checkpoint selection and stopping: the paper (Algorithm 1) states 500 epochs with no early stopping or selection; the released code selects the first epoch with maximum validation accuracy and stops 20 epochs later. On the clean split this freezes selection at epochs 5–8. Group B (paper Algorithm 1) is not yet implemented.
* Evaluation protocol: the released `mainqmf` scores all labelled pixels and the released split leaks augmented copies across train/test. Which protocol produced Table 8 cannot be determined from the released code. On the diagnostic runs, the two evaluation sets give almost identical OA (B.1 vs B.2).
* The authors' unseeded augmentation draws and their Baidu-hosted input files are unavailable (deterministic reconstruction with `aug_seed = 430`; Trento LiDAR channel 0 verified against MFT).
* The paper's std convention (ddof) is not stated; framework drift (torch 2.0/2.1 → 2.14) means agreement could only ever be statistical.
* Paper-text architecture features (multi-head CCA, learnable α/β fusion) are not in the released code; this reproduction follows the released architecture, which matches Table 9's parameter counts exactly.

