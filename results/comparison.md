# UDFNet reproduction: comparison with the published results

Published values: UDFNet column of Tables 5, 6 and 8 of the paper only (`docs/published_results.yaml`). Differences are reproduced − published. The CI columns are informational; no reproduced/not-reproduced verdict is computed. Timings are informational only (hardware differs from the paper's).

## Trento — clean fixed-split protocol vs. paper Table 8

Runs: 10 (seeds 430–439); test pixels: 29,395; config hash `39c27a76bd4da2b8`.

| Metric | Published (paper) | Reproduced (mean ± std, ddof=1) | Difference | 95 % CI of our mean (info) | Published mean inside CI (info) |
|---|---|---|---|---|---|
| OA (%) | 99.76 ± 0.09 | 97.06 ± 1.18 | -2.70 | [96.22, 97.90] | no |
| AA (%) | 99.58 ± 0.15 | 95.89 ± 1.07 | -3.69 | [95.13, 96.65] | no |
| Kappa (×100) | 99.69 ± 0.11 | 96.07 ± 1.56 | -3.62 | [94.96, 97.19] | no |
| 1. Apple Trees (%) | 99.73 | 99.30 ± 0.63 | -0.43 | [98.85, 99.75] | yes |
| 2. Buildings (%) | 99.02 | 99.05 ± 0.78 | +0.03 | [98.49, 99.60] | yes |
| 3. Ground (%) | 99.53 | 95.48 ± 2.55 | -4.05 | [93.65, 97.31] | no |
| 4. Wood (%) | 100.00 | 96.87 ± 2.70 | -3.13 | [94.94, 98.79] | no |
| 5. Vineyard (%) | 99.95 | 99.39 ± 0.68 | -0.56 | [98.90, 99.87] | no |
| 6. Roads (%) | 99.18 | 85.26 ± 5.82 | -13.92 | [81.09, 89.42] | no |

Training: epochs run 26.2 (range 25–28); best epoch 6.2; stop reasons {'early_stop': 10, 'max_epochs': 0}; LR reductions 0.

## augsburg_clean: no summary available

## berlin_clean: no summary available

---

## DIAGNOSTIC (not a headline result): Trento released-code protocol

Reproduces the released code's augment-then-split protocol, **including its intentional train/test leakage** (augmented copies of the same pixels on both sides of the split). These numbers are never combined with, or substituted for, the clean results above.

Runs: 10; config hash `21b8266f5bf49a4f`.

| Evaluation set | OA (%) | AA (%) | Kappa (×100) | OA − clean Trento OA (protocol effect) |
|---|---|---|---|---|
| fixed Table-4 test pixels (29,395) | 99.56 ± 0.15 | 99.30 ± 0.25 | 99.41 ± 0.20 | +2.50 |
| all labelled pixels, as released mainqmf (30,214) | 99.56 ± 0.16 | 99.15 ± 0.36 | 99.41 ± 0.21 | +2.50 |

