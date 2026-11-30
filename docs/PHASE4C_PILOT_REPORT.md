# Phase 4C: pilot report (Gate 1): Trento clean protocol, seed 430

Status: **for review.** Only this single run has been executed. The remaining 39 runs have not been launched.

## 1. Sequence executed

1. Campaign tools implemented: `scripts/{preflight,run_campaign,aggregate_runs,compare_to_paper,validate_results}.py`
   and `tests/test_campaign_tools.py`. No existing implementation file changed.
2. Tests: 20 new campaign-tool tests pass; the **full suite passes, 166 tests** (146 earlier + 20 new).
3. **Pre-flight passed (8 of 8 checks).** Results are recorded in `experiments/campaign_manifest.json`:

   | Check | Result |
   |---|---|
   | Code state | HEAD `65bed941…`; no tracked changes; SHA-256 of the 7 uncommitted Phase 4C files recorded |
   | Test suite | 166 passed |
   | Parameter counts | exact: 931,514 / 947,003 / 955,324 |
   | Equivalence with the original | max \|Δ\| = 0 |
   | Dataset integrity | regenerated report **byte-identical** to the committed `results/dataset_report.json` (SHA-256 `1f0157c6…`) |
   | Configs | all settings as approved; hashes frozen: `39c27a76…`, `1da1feb0…`, `fc9f7d1a…`, `21b8266f…` |
   | Checkpoint isolation | target subtrees fresh; clean and diagnostic subtrees disjoint |
   | Environment | 6.9 GB GPU free, 212 GB disk, 5.0 GB RAM, dataset paths resolve |

4. **Pilot launched:** Trento clean protocol, seed 430 only (`run_campaign.py --pilot`).

## 2. Pilot outcome

| | Value |
|---|---|
| Halt conditions | **none triggered** (all checks of plan Sec. 5.3 passed) |
| Epochs run / best epoch / stop reason | 26 / **6** / early_stop |
| Learning rate | 1e-4 at every epoch; 0 reductions; scheduler bad-epoch counter equal to the early-stopping counter at every epoch (audit H.6 confirmed on real training) |
| Non-finite batch losses | 1 (epoch 1, the released first-batch NaN) |
| Training time / evaluation time (informational) | 90.7 s / 8.1 s |
| **Test (29,395 fixed pixels), fused** | **OA 95.70 %, AA 94.23 %, Kappa 94.27** |
| Test, HSI-only / radar-only OA | 94.17 % / 84.58 % |
| Per-class (Apple Trees, Buildings, Ground, Woods, Vineyard, Roads) | 99.33, 99.64, 94.39, 94.49, 99.62, 77.88 |
| Paper Table 8 (reference) | OA 99.76 ± 0.09, AA 99.58 ± 0.15, Kappa 99.69 ± 0.11; per-class 99.73, 99.02, 99.53, 100.00, 99.95, 99.18 |

Main confusions (rows = true class): Woods → Buildings 442; Roads → Buildings 468; Roads → Ground 204.

### Independent validation of the pilot (`validate_results.py`; report in `experiments/_progress/`)

| Check | Result |
|---|---|
| Inventory, hash, protocol | pass |
| Test-mask identity (SHA-256 against the dataset report) | pass |
| Metrics recomputed without sklearn | identical |
| Coverage: coordinates and labels against the mask-derived set | identical (29,395) |
| `model_best.pt` re-prediction (full test set) | identical |
| Training-log consistency (best = first argmax, stop rule, constant LR, NaN only in epoch 1) | pass |
| **Bitwise re-run from scratch** (into `experiments/_verify/`) | metrics, log and predictions identical |

## 3. Finding that requires your decision: validation accuracy saturates at epoch 6

Validation-side observations only (`train_log.csv`):

| Epoch | 1 | 2 | 3 | 4 | 5 | **6** | 7–26 |
|---|---|---|---|---|---|---|---|
| Validation fused accuracy | 0.159 | 0.764 | 0.978 | 0.992 | 0.998 | **1.000** (492/492) | 0.998–1.000 |
| Training loss (scaled mean) | NaN | 1.117 | 0.842 | 0.612 | 0.472 | 0.339 | 0.265 → **0.026** |
| Validation loss | 5.27 | 3.35 | 2.16 | 1.51 | 1.18 | 0.78 | 0.54 → 0.09 (min 0.085, epoch 24) |

**Mechanism.** Under the released rule (improvement = strictly `>` the best fused validation accuracy):
* once validation accuracy is 100%, **no later epoch can ever count as an improvement**;
* so `model_best.pt` is frozen at epoch 6, and early stopping fires exactly 20 epochs later, at epoch 26, whatever
  happens in between;
* the evaluated model is the epoch-6 model, while training and validation loss keep falling for 20 more epochs.

This is the released code's behaviour, reproduced bit-for-bit (Phase 4B). It is a consequence of four released
choices together:
1. strict `>`;
2. a small validation set (492 samples);
3. validation made of augmented copies of training-subset pixels;
4. a training set that is easy to fit.

**Paper vs. code on this point.**
* Paper Algorithm 1 lists "Maximum epochs E = 500" and loops `for epoch = 1 to E`, then goes to inference. It
  describes no early stopping and no validation-based checkpoint selection.
* Sec. 4.1 says 20% of the training set is taken as validation, without saying what it is used for.
* The released code adds early stopping (patience 20) and best-validation-accuracy selection.
* Phase 1 approved "paper values where stated, code mechanics where the paper is silent". The pilot shows that, on the
  clean split, this combination selects the epoch-6 model.

**Whether the authors' own runs saturated the same way is unknown.** In their released protocol the validation set is
drawn from the leaky augmented pool, which is likely at least as easy, and their evaluation includes training pixels.
The Trento diagnostic runs (released protocol) will show whether saturation also occurs there.

**Methodological caution.** Any change to the protocol now would be made **after a test result has been seen**, which
the campaign rules forbid as tuning. The finding above rests only on validation-side and training-side evidence (the
saturation mechanism), but the decision is yours, and whatever is decided must be documented as a post-pilot protocol
decision.

### Options (no recommendation to "fix" results)

| Option | What changes | Source support | Consequence |
|---|---|---|---|
| **A. Continue unchanged** | nothing | released code (approved Phase 1/4A spec) | Pre-registered protocol kept. Expect large Trento discrepancies vs. Table 8, reported honestly with this mechanism. Campaign is short (Trento runs ~26 epochs) |
| **B. Paper Algorithm 1 literally** | train all 500 epochs; evaluate the final-epoch model; no early stopping or validation selection | paper Algorithm 1 | Departs from the released code. Validation is still logged but unused. Much longer runs (500 epochs: about 50 / 40 / 208 / 49 min per run; about 58 h in total) |
| **C. A + B** | headline = A (pre-registered); B as a pre-declared, clearly labelled secondary analysis | both | Most informative; roughly doubles compute. B decided now and documented as post-pilot |
| ~~D. Change `>` to `>=`, or select by validation loss~~ | — | **no source** (neither paper nor code) | not proposed: it would be an invention |

The pilot run (A) is kept unchanged under every option.

## 4. Status

* `experiments/trento/fixed_split/seed_430/` holds the complete pilot run (completion marker written; it will be
  skipped, not overwritten).
* `experiments/_verify/trento/fixed_split/seed_430/` holds the bitwise re-run.
* No other run has been launched.
* Untracked (uncommitted) Phase 4C files: 5 scripts, 1 test file, `docs/PHASE4C_EXECUTION_PLAN.md`, and this report.
* `experiments/` is git-ignored.
