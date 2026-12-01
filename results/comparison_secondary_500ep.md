# UDFNet reproduction: Group B secondary analysis (500 epochs, final-epoch model)

Secondary, post-pilot analysis (docs/PHASE4C_EXECUTION_PLAN.md Sec. 13). It is not the headline result and never replaces or adjusts Group A. No reproduced/not-reproduced verdict is computed.

## Trento — Group B: 500 epochs, final-epoch model, constant LR (secondary analysis) vs. paper Table 8

Runs: 10; all runs exactly 500 epochs: True; evaluated checkpoint: final epoch (checkpoint.pt); no best-validation selection; config hash `401705f2f86bd579`.

| Metric | Published (paper) | Group B (mean ± std, ddof=1) | Difference B − paper | Group A clean | Difference B − A |
|---|---|---|---|---|---|
| OA (%) | 99.76 ± 0.09 | 97.94 ± 0.21 | -1.82 | 97.06 ± 1.18 | +0.89 |
| AA (%) | 99.58 ± 0.15 | 96.70 ± 0.43 | -2.88 | 95.89 ± 1.07 | +0.82 |
| Kappa (×100) | 99.69 ± 0.11 | 97.25 ± 0.28 | -2.44 | 96.07 ± 1.56 | +1.17 |
| 1. Apple Trees (%) | 99.73 | 98.33 ± 0.39 | -1.40 | 99.30 ± 0.63 | -0.97 |
| 2. Buildings (%) | 99.02 | 99.31 ± 0.41 | +0.29 | 99.05 ± 0.78 | +0.26 |
| 3. Ground (%) | 99.53 | 97.14 ± 1.72 | -2.39 | 95.48 ± 2.55 | +1.66 |
| 4. Wood (%) | 100.00 | 99.07 ± 0.64 | -0.93 | 96.87 ± 2.70 | +2.21 |
| 5. Vineyard (%) | 99.95 | 99.86 ± 0.02 | -0.09 | 99.39 ± 0.68 | +0.47 |
| 6. Roads (%) | 99.18 | 86.52 ± 2.52 | -12.66 | 85.26 ± 5.82 | +1.27 |

