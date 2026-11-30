# Phase 4B: training integration and smoke-test report

Status: **for review.** No full experimental runs have been launched.

Baseline commits: `f1782d5` (Phase 2), `788fbf3` (Phase 3B), `12626c4` (docs). Specification:
`docs/PHASE4A_TRAINING_AUDIT.md`.

Hardware and software: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), torch 2.14.1+cu130, Python 3.12.13.

## 1. Phase 4A decisions applied

| # | Decision | Implementation |
|---|---|---|
| 1 | Restart interrupted runs from scratch; skip completed runs; no lossy resume | `training/experiment.py`: run in `seed_<n>.partial/`, rename on completion. Leftover partials are renamed `.failed-<k>` and config-changed runs `.stale-<k>`; neither is ever deleted. |
| 2 | 10 Trento diagnostic runs (seeds 430–439), kept separate | `configs/trento_repo_protocol.yaml` writes to `experiments/trento/released_code_intended/`. Nothing in the pipeline mixes it with clean results. |
| 3 | Confusion matrix with explicit labels 1..K; an absent class raises | `utils/metrics.py` raises `ValueError` for an absent class, for predictions outside 1..K, and for label 0. |
| 4 | Times reported for information only | `metrics.json` has `timing_seconds` with the note "informational only; hardware differs from the paper's". |

## 2. Scheduler vs. early stopping (re-verified; behaviour preserved exactly)

* **Same metric:** both read the fused validation accuracy (`hsi_sar_acc`) once per epoch. `scheduler.step(metric)`
  runs before the strict-`>` early-stopping test, as in `main.py` lines 275–281.
* **Counters start together:** early stopping starts with best = −inf and 0 epochs without improvement, and the
  scheduler starts with best = −inf and `num_bad_epochs = 0`.
* **They stay identical:** with validation accuracy in steps of 1/N and N < 10,000, every strict improvement also
  clears the scheduler's relative threshold of 1e-4 (audit H.6).
* **The scheduler never activates:** it needs 51 consecutive bad epochs, but early stopping fires at 20. If a run
  instead reaches 500 epochs, the counter never exceeded 19.
* **Tests** (`tests/test_training.py`) drive the real `ReduceLROnPlateau` through our `epoch_end_update`:
  * 300 random accuracy trajectories at each validation size (459 / 492 / 1,692);
  * a 500-epoch never-stopping trajectory;
  * counters are equal at every epoch and the learning rate never changes.
* **Smoke runs:** `lr_reductions = 0` and `final_lr = 1e-4` in every run.
* **Consequence (documented, not changed):** the released configuration trains at a **constant learning rate of
  1e-4**. The scheduler is inert, which matches the paper's silence about any LR schedule.

## 3. Reference-loop equivalence (written first, as instructed)

`tests/test_trainer_equivalence.py` compares two sides.

* **Reference:** a verbatim transcription of `main.py` `train()` lines 212–298, built from the original
  `set_seed`, `save_checkpoint`, `get_optimizer`, `model_forward_train`, `model_forward_eval`, `model_eval`,
  `rank_loss`, `CustomDataset`, `History` and `Netqmf`, all compiled read-only from `UDFNet-Original`.
  * `train()` itself cannot run, because it is hard-wired to cached Trento tensors and parses the command line at
    import.
  * The only transcription changes are dropping `verbose=True` (it no longer exists in torch 2.14 and only printed)
    and dropping `tqdm` and the logger calls. Neither carries state or uses RNG.
* **Ours:** `training.trainer.train_from_scratch` with `models.UDFNet` and `training.losses`.

| Compared (bitwise) | Synthetic, 3 epochs × 4 batches (optimizer steps cross epoch boundaries) | Real clean Trento, 1 epoch (31 batches) |
|---|---|---|
| Initial weights (same seed, CPU initialisation) | identical | identical |
| Per-batch losses, including the first-batch NaN | identical | identical |
| Per-epoch validation loss and HSI / SAR / fused accuracy | identical | identical |
| Final weights and BN buffers | identical | identical |
| Final gradients (leftover partial accumulation) | identical | identical |
| Adam state (`step`, `exp_avg`, `exp_avg_sq`) and parameter groups | identical | identical |
| Scheduler state | identical | identical |
| History arrays (HSI, SAR) | identical | identical |
| `global_step`, `n_no_improve`, `best_metric` | identical | identical |
| `checkpoint.pt` / `model_best.pt` contents | identical | identical |
| Global RNG states after training (Python, numpy, torch CPU, CUDA) | identical | identical |
| `set_seed` port: RNG states and cuDNN flags | identical | — |

**Exact differences: none.** Every compared quantity is bit-for-bit equal.

**Negative controls** (`negative_controls.py`, a scratchpad script, synthetic data). Each perturbation of our side
must make the comparison fail. The unperturbed baseline passes, and **6 of 6** perturbations were detected:
1. gradient accumulation 2 instead of 3;
2. run seed 431 instead of 430;
3. weight decay 1e-4 instead of 1e-5;
4. ranking-loss weight 0.5 instead of 1;
5. L1 sparsity switched on;
6. **one extra global-RNG draw per epoch** (this shows the test detects random-number-consumption drift).

## 4. Other verification (tests)

| Area | Test | Result |
|---|---|---|
| Gradient accumulation | 12 batches → exactly 4 optimizer steps (global steps 3, 6, 9, 12); real training sets have 31 / 29 / 106 batches per epoch (none a multiple of 3) | pass |
| Non-finite loss | first batch NaN, counted (`n_nonfinite_batch_losses = 1`), training continues | pass |
| Dead parameter | `alpha.grad is None`, as released | pass |
| RNG hygiene | building **and** iterating the Trento, Augsburg and Trento-diagnostic bundles leaves Python, numpy and torch global RNG states unchanged; iterating the Berlin bundle leaves them unchanged | pass |
| Test-set isolation | a guarded test set records zero accesses while the trainer runs | pass |
| Checkpoint round trip | `model_best.pt` in a fresh model reproduces the saved predictions exactly; `checkpoint.pt` restores model, optimizer and scheduler state; the stored epoch matches `best_epoch` / `epochs_run` | pass |
| Prediction recompute | metrics recomputed from `predictions_test.npz` equal `metrics.json` (OA, AA, Kappa, confusion matrix); coordinates equal the test set | pass |
| Failure recovery | an interrupted `.partial` is moved to `.failed-1` and the run restarts; a completed run is skipped; a changed config moves the old run to `.stale-1` | pass |
| Config hash | ignores local paths and the seed list; detects hyper-parameter changes; local paths are redacted in saved configs | pass |
| Metrics | sklearn, independent numpy and the `mainqmf` transcription agree (K = 6/7/8, three accuracy levels); K×K order holds when a class is never predicted; absent class, out-of-range and label-0 cases raise; Kappa ×100 | pass |
| Determinism (real Trento, 3 epochs) | seed 430 twice gives an identical `train_log.csv`, `model_best.pt`, predictions and metrics; seed 431 differs | pass |

**Full suite: 146 passed, 0 skipped, 0 failed.** That is 116 from Phases 2–3 plus 30 new.

## 5. Real-data smoke runs (1 epoch, seed 430, `scripts/smoke_test.py`)

Outputs are in `experiments/_smoke/run_1/` (all four configs) and `run_2/` (Trento repeated), both git-ignored.
Accuracies after one epoch, about 10–35 optimizer steps, are **meaningless**; they only exercise the pipeline.

| | Trento | Augsburg | Berlin | Trento diagnostic |
|---|---|---|---|---|
| Epochs / global steps / stop reason | 1 / 31 / max_epochs | 1 / 29 / max_epochs | 1 / 106 / max_epochs | 1 / 31 / max_epochs |
| Non-finite batch losses (first batch) | 1 | 1 | 1 | 1 |
| LR reductions / final LR | 0 / 1e-4 | 0 / 1e-4 | 0 / 1e-4 | 0 / 1e-4 |
| Evaluation coverage | 29,395 / 29,395 | 77,533 / 77,533 | 461,851 / 461,851 | test_fixed 29,395; all-labelled 30,214 |
| Metrics recomputed from saved predictions | identical | identical | identical | identical (both sets) |
| `model_best.pt` reproduces the first 2,000 predictions | yes | yes | yes | yes (both sets) |
| Training time for 1 epoch / evaluation time | 6.0 s / 10.5 s | 4.7 s / 26.2 s | 24.5 s / 232.9 s | 5.8 s / 22.1 s |
| OA after 1 epoch (meaningless) | 13.28 | 38.78 | 78.31 | 13.28 / 13.35 |

* After one epoch, Trento and Augsburg predict essentially a single class (13.28% = 3,905/29,395, the share of class 1;
  38.78% = 30,065/77,533, the share of class 2). That is expected after so few steps at lr 1e-4.
* Measured times include first-epoch start-up and checkpoint I/O. They are somewhat above the Phase 4A estimates
  (Berlin evaluation 3.9 min vs. about 2.8 min estimated) and are **informational only**.

**Gradient flow** (fresh seeded model, all four configs identical in pattern):
* **Batch 1:** every parameter except the dead `alpha` has a finite gradient. The 6 CCA query/key/value conv
  parameters have **all-zero** gradients. This is exact released behaviour: the CCA output is `gamma · O + x` with
  `gamma` initialised to 0, so the attention branch receives no gradient until `gamma` moves.
* **After the first optimizer step (batch 4):** every parameter except `alpha` has a non-zero, finite gradient.
  77 of 78 parameter tensors changed (only `alpha` did not).

## 6. Exact differences from the released code introduced in Phase 4B

| Item | Kind | Effect on numerics |
|---|---|---|
| `ReduceLROnPlateau` without `verbose=True` | API (the argument was removed in torch 2.14; it only printed) | none (verified) |
| `.to(device)` instead of `.cuda()` | implementation | none (verified) |
| Evaluation under `torch.no_grad()` (released `mainqmf` did not use it) | implementation | none: same outputs, less memory |
| `torch.load(..., weights_only=True, map_location=...)` | implementation | none (round trip verified) |
| Lossy released resume not reproduced; restart from scratch | Phase 4A decision 1 | runs are deterministic, so a restart equals an uninterrupted run |
| Confusion matrix with explicit labels 1..K; absent classes raise | Phase 4A decision 3 | identical whenever all classes are present (all fixed test sets) |
| Evaluation on fixed test pixels (headline); `mainqmf`'s all-labelled evaluation only in the diagnostic | approved protocol | — |
| Extra logging (per-epoch CSV, non-finite counts, LR, timings, HSI-only / radar-only metrics) | logging only | none |

## 7. Files

* **New:** `utils/seed.py`, `utils/checkpoint.py`, `utils/metrics.py`, `training/optimizer.py`,
  `training/trainer.py`, `training/evaluation.py`, `training/experiment.py`, `main.py`, `scripts/smoke_test.py`,
  `tests/test_trainer_equivalence.py`, `tests/test_training.py`, `tests/test_metrics.py`,
  `tests/test_reproducibility.py`, and this report.
* **Modified:**
  * `utils/original_repo.py`: added `extract_definitions` (compiles original `class` definitions too, needed for
    `CustomDataset`); additive only.
  * `docs/DEVIATIONS.md`, `docs/PHASE4A_TRAINING_AUDIT.md` (status and decisions), `README.md`.
* **Unchanged (verified against `788fbf3`):** `models/`, `training/losses.py`, `datasets/`, `configs/`,
  `utils/parameter_count.py`, `utils/equivalence.py`, `utils/config.py`. `UDFNet-Original` is untouched.

## 8. Open items before Phase 4C / 5

None blocking. For awareness:

1. Measured per-run times will set the real campaign duration. Early stopping decides the epoch count; the
   Phase 4A bounds still apply.
2. The full 30 + 10 runs have **not** been launched; they await your approval.
