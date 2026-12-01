# Phase 4C: experimental execution plan (40 runs + post-pilot secondary analysis)

Status:
* **Sections 1–12: approved 2026-11-30** (Group A: the pre-registered plan).
* **Section 13, Group B:** the protocol is specified by the user's Trento campaign instruction: 500 epochs, no early
  stopping, final-epoch evaluation, and the scheduler disabled at a constant LR of 1e-4. For Trento it is
  **implemented, tested, committed (`20fd3a2`) and executed** (Sections 13.9 and 15). Augsburg and Berlin Group B
  are not implemented.
* **Section 16, Group C (Trento):** the released augment-before-split pipeline with Group B training, requested by
  the user after Group B. **Implemented and tested; not yet run** (awaiting approval). Runs only through the
  standalone `group_c.py`.
* **Executed (Trento only):**
  * pre-flight, three times, all passed (the third froze the Group B hash);
  * Group A clean, 10 of 10 runs (seed 430 is the pilot, preserved);
  * Group A diagnostic, 10 of 10 runs;
  * Group A independent validation: 140 of 140 checks passed (see Section 14);
  * Group B, 10 of 10 runs, each exactly 500 epochs; independent validation 64 of 64 checks passed (see Section 15).
* Augsburg and Berlin have not been started.

Code baseline: commit `65bed94` (Phase 4B). Specification: `docs/PHASE4A_TRAINING_AUDIT.md` (approved).

Measured inputs come from the committed configs, the Phase 4B smoke runs (`experiments/_smoke/`) and the Phase 4A
benchmark.

---

## 1. Run inventory: two strictly separated groups

| Group | Config | Protocol tag | Seeds | Runs | Evaluation set(s) | Role |
|---|---|---|---|---|---|---|
| **A: clean headline** | `configs/trento.yaml` | `fixed_split` | 430–439 | 10 | `test` (29,395 fixed test pixels) | compared with paper Table 8 |
| | `configs/augsburg.yaml` | `fixed_split` | 430–439 | 10 | `test` (77,533) | compared with paper Table 6 |
| | `configs/berlin.yaml` | `fixed_split` | 430–439 | 10 | `test` (461,851) | compared with paper Table 5 |
| **B: diagnostic** | `configs/trento_repo_protocol.yaml` | `released_code_intended` | 430–439 | 10 | `test_fixed` (29,395) and `eval_all_labelled` (30,214) | quantifies the released protocol's leakage; **never a headline result** |

**Total: 40 runs.** All use `aug_seed = 430`, a single shared augmentation realisation (Decision 3A-B).

## 2. Configuration conformance with the approved specification (Phase 4A)

Read from the committed configs with the committed `config_hash`:

| Setting | Approved (4A) | Trento | Augsburg | Berlin | Trento diagnostic |
|---|---|---|---|---|---|
| Optimizer, lr, weight decay | Adam, 1e-4, 1e-5 | ✓ | ✓ | ✓ | ✓ |
| Batch size, gradient accumulation | 64, ×3 | ✓ | ✓ | ✓ | ✓ |
| Maximum epochs, early stopping | 500, 20 | ✓ | ✓ | ✓ | ✓ |
| ReduceLROnPlateau | max, 50, 0.3 (inert) | ✓ | ✓ | ✓ | ✓ |
| Ranking-loss weight, L1 sparsity | 1.0, OFF | ✓ | ✓ | ✓ | ✓ |
| Patch size, validation split | 11; 0.2 with `random_state=128` | ✓ | ✓ | ✓ | ✓ |
| `aug_seed`, run seeds | 430; 430–439 | ✓ | ✓ | ✓ | ✓ |
| Evaluation batch size | 200 | ✓ | ✓ | ✓ | ✓ |
| Local paths resolved | all | ✓ | ✓ | ✓ | ✓ |
| **Config hash** (first 16 hex digits) | frozen at pre-flight | `39c27a76bd4da2b8` | `1da1feb0f06f88f7` | `fc9f7d1a9e8f6d71` | `21b8266f5bf49a4f` |

The four configs are identical in every training setting; they differ only in dataset and protocol. The hashes are
frozen into the campaign manifest at pre-flight. Any run whose hash differs from the frozen value is rejected.

## 3. Execution order

1. **Gate 0, pre-flight (Section 7).** Nothing runs unless every check passes.
2. **Gate 1, pilot: Trento clean seed 430 only, full length.** I report it to you and pause for review: epochs, stop
   reason, constant learning rate, the single first-batch NaN, coverage, and the validation curve.
3. On approval, run the rest in this order. Each block is one `main.py` process, which builds its dataset bundle once
   and frees it at the end:
   1. Trento clean, seeds 431–439;
   2. Augsburg clean, seeds 430–439;
   3. Berlin clean, seeds 430–439;
   4. Trento diagnostic, seeds 430–439 (last, in its own process and output tree).
4. After each block, an automatic progress note. The campaign **halts automatically** on any condition in
   Section 5.3.

Seeds run in ascending order. Runs are strictly sequential: one process, one GPU job at a time, never concurrent.

## 4. Output structure and required artifacts (git-ignored)

```
experiments/
  campaign_manifest.json                  commit, frozen config hashes, environment, pre-flight results, timeline
  trento/fixed_split/seed_430/ ... seed_439/
  augsburg/fixed_split/seed_430/ ... seed_439/
  berlin/fixed_split/seed_430/ ... seed_439/
  trento/released_code_intended/seed_430/ ... seed_439/     <- diagnostic: separate protocol subtree
  _smoke/                                                    <- Phase 4B smoke outputs, untouched
```

**Every run directory must contain:**

| Artifact | Content |
|---|---|
| `config_resolved.yaml` | resolved config, local paths redacted |
| `train_log.csv` | per epoch: scaled training loss, non-finite count, global step, validation loss and HSI / SAR / fused accuracy, learning rate, improvement flag, `n_no_improve`, best metric, scheduler bad-epoch counter |
| `checkpoint.pt` | last epoch: model, optimizer, scheduler, counters |
| `model_best.pt` | first epoch with the maximum fused validation accuracy |
| `predictions_test.npz` (clean) or `predictions_test_fixed.npz` + `predictions_eval_all_labelled.npz` (diagnostic) | coordinates, `y_true`, fused / HSI-only / radar-only predictions |
| `metrics.json` | written last, atomically; the completion marker. Holds the config hash, seed, training summary (epochs, best epoch, stop reason, LR reductions, non-finite count), OA / AA / Kappa / per-class / confusion matrix for each evaluation set (plus HSI-only and radar-only), paper-unit values, informational timings, preprocessing block, test-mask SHA-256, environment |

A run without all of these, or with a missing or invalid `metrics.json`, is incomplete.

## 5. Checkpoint selection, failure recovery and completed-run detection

### 5.1 Checkpoint selection (released behaviour)

* `model_best.pt` is the **first** epoch reaching the maximum fused validation accuracy (strict `>`).
* Validation uses only the training-pixel validation subset; the test set is never used for selection.
* The test metrics reported come only from `model_best.pt`.

### 5.2 Recovery and completion (approved decision 4A-1)

* **Completed:** `seed_<n>/metrics.json` exists and its `config_hash` equals the frozen hash. The run is skipped.
* **Interrupted:** a `seed_<n>.partial/` directory is left over. It is renamed to `.failed-<k>` (never deleted), and
  the run restarts from scratch with the same seed. Runs are deterministic (verified in 4B), so the restart equals an
  uninterrupted run.
* **Stale:** a completed run with a different hash is renamed to `.stale-<k>` and re-run. Under the frozen-hash rule
  this should never occur; if it does, the campaign halts and I report.
* **Restarting the campaign:** re-invoking the same commands is idempotent. Only incomplete runs execute.

### 5.3 Automatic halt conditions (checked after every run)

The campaign stops, leaving every finished run intact, if any of these occur:

| Condition | Reason |
|---|---|
| `lr_reductions > 0` | would contradict audit H.6 |
| `n_nonfinite_batch_losses_total != 1` | only the released first-batch NaN is expected; more would mean a numerical problem such as energy overflow |
| evaluation coverage ≠ fixed-set size, or per-class test counts ≠ the paper tables | coverage or integrity error |
| metrics recomputed from the predictions ≠ `metrics.json` | reporting error |
| config hash ≠ frozen hash | configuration drift |
| any exception, or `stop_reason` not in {`early_stop`, `max_epochs`} | |

## 6. Resource estimates

### 6.1 Memory and disk (measured)

| | Trento | Augsburg | Berlin | Trento diagnostic |
|---|---|---|---|---|
| Peak GPU memory, training / evaluation (allocator, excl. CUDA context of ~0.3–0.5 GB) | 0.22 / 0.18 GB | 0.22 / 0.19 GB | 0.22 / 0.20 GB | ≈ Trento |
| Host RAM: bundle steady (peak while building) | ~0.1 GB | ~0.2 GB | ~0.9 GB (~2.5 GB) | ~0.2 GB |
| Disk per run (2 × 11 MB checkpoints + predictions + logs) | 22.2 MB | 22.6 MB | 23.6 MB | 22.3 MB |
| Disk for 10 runs | 0.22 GB | 0.23 GB | 0.24 GB | 0.22 GB |

**Campaign disk use is about 0.9 GB**, against 213 GB free. The GPU currently has 5.9 GB free; 2.1 GB is in use by
other applications.

### 6.2 Runtime

The number of epochs is not knowable in advance; early stopping decides it, between 21 and 500. The basis for each
figure:
* **Per-epoch time:** measured in the 1-epoch smoke runs, which include start-up and checkpoint I/O, so it is
  conservative: 6.0 / 4.7 / 24.5 / 5.8 s. The steady-state benchmark gave 3.5 / 3.8 / 13.8 s.
* **Evaluation time (measured):** 10.5 / 26.2 / 232.9 / 22.1 s.
* **"Plausible" epoch counts:** an inference only, from scaling the paper's Table 10 training times: Trento about 80,
  Augsburg about 100, Berlin about 105.

| Per run | Trento | Augsburg | Berlin | Trento diagnostic |
|---|---|---|---|---|
| 21 epochs (earliest stop) | 2.3 min | 2.1 min | 12.5 min | 2.4 min |
| Plausible (~80 / 100 / 105 / 80 epochs) | 8.2 min | 8.3 min | 46.8 min | 8.1 min |
| 500 epochs (cap) | 50 min | 40 min | 208 min | 49 min |

| 10 runs | Trento | Augsburg | Berlin | Diagnostic | **Total** |
|---|---|---|---|---|---|
| Minimum | 0.4 h | 0.35 h | 2.1 h | 0.4 h | **~3.2 h** |
| Plausible | 1.4 h | 1.4 h | 7.8 h | 1.4 h | **~12 h** |
| Maximum | 8.4 h | 6.6 h | 34.7 h | 8.1 h | **~58 h** |

Berlin dominates. Its evaluation alone takes about 4 minutes per run, 39 minutes over 10 runs.

**Practical requirements (user side):** AC power, and Windows sleep and hibernation disabled for the duration. Sleep
would suspend the process; recovery would then restart that run from scratch.

## 7. Pre-flight checks (Gate 0)

**New script `scripts/preflight.py`** (Section 10). Every check must pass, and the results go into
`experiments/campaign_manifest.json`.

1. **Code state:** working tree clean; HEAD = `65bed94` (or a later approved commit), recorded in the manifest.
2. **Tests:** full suite, 146 passing.
3. **Architecture:** `scripts/verify_parameters.py` gives exact counts; `scripts/verify_against_original.py` gives
   max |Δ| = 0.
4. **Dataset integrity:** regenerate the dataset report into a temporary location and byte-compare it with the
   committed `results/dataset_report.json` (SHA-256 `1f0157c6…`). This re-proves shapes, counts, zero leakage,
   determinism fingerprints, input-file SHA-256s and test-mask hashes.
5. **Config hashes:** compute and freeze the four hashes; check every config field against Section 2.
6. **Checkpoint isolation:**
   * the four target subtrees under `experiments/` contain no runs, or only completed runs whose hash matches;
   * no `.partial` directories exist;
   * the subtrees for the clean and diagnostic protocols are disjoint;
   * `experiments/_smoke` is never read.
7. **Environment:** CUDA available; free GPU memory over 1 GB; free disk over 5 GB; free RAM over 3 GB; local paths
   resolve.

## 8. Aggregation and comparison with the paper

**New scripts `scripts/aggregate_runs.py` and `scripts/compare_to_paper.py`, committed outputs in `results/`.**

**Input selection, enforced:**
* clean summaries read **only** `experiments/<dataset>/fixed_split/seed_43[0-9]/metrics.json`;
* the diagnostic summary reads only `experiments/trento/released_code_intended/...`;
* the aggregator refuses to run unless it finds exactly 10 completed runs (seeds 430–439) with one identical config
  hash per group, and refuses mixed protocols.

**Per group:**
* per-run values in paper units: OA %, AA %, Kappa ×100, per-class %;
* **mean ± std (ddof = 1, as approved)**, with std ddof = 0 also stored;
* min, max, and best epochs;
* stop reasons;
* informational timings.

**Clean outputs:**
* `results/{trento,augsburg,berlin}_summary.json`;
* `results/comparison.md`, one table per dataset against **only** paper Tables 8 / 6 / 5 (UDFNet column,
  `docs/published_results.yaml`). Rows are OA, AA, Kappa and each class. Columns:
  * published mean ± std (per-class values are published without std);
  * reproduced mean ± std;
  * absolute difference (reproduced − published), in percentage points or Kappa ×100 points;
  * informational: the 95% t-interval of our mean (df = 9), and whether the published mean lies inside it.
* No "reproduced: yes/no" verdict is computed. Discrepancies are reported plainly, and nothing is tuned in response.

**Diagnostic outputs (never in the headline tables):**
* `results/trento_released_code_diagnostic_summary.json`;
* a separate, clearly labelled section at the end of `comparison.md`, reporting both evaluation sets and the
  difference from the clean Trento result (the protocol effect);
* the diagnostic numbers are never averaged with, substituted for, or placed in the same table as clean results.

## 9. Independent validation of the final results

**New script `scripts/validate_results.py`.** It is independent of the code that produced the numbers.

1. **Inventory:** exactly 40 completed runs (4 × seeds 430–439); no `.partial`; hashes equal the frozen manifest.
2. **Independent metric recomputation:** every metric recomputed from each `predictions_*.npz` with the independent
   numpy implementation (not the sklearn path that wrote `metrics.json`); exact agreement on confusion matrices,
   with a tolerance of 1e-12 on floats.
3. **Coverage and identity:**
   * prediction coordinates equal the fixed test set exactly (rebuilt from the masks / Trento split cache and hashed
     against the dataset report);
   * per-class counts equal paper Tables 1, 2 and 4;
   * for the diagnostic, both sets are checked.
4. **Checkpoint → predictions:** reload `model_best.pt` and re-predict: full test sets for Trento, Augsburg and the
   diagnostic; a 20,000-pixel random sample (seed 0) for Berlin, for time reasons. Predictions must be identical.
5. **Training-log consistency:**
   * `best_epoch` equals the first argmax of `val_fused_acc`;
   * `stop_reason` agrees with `n_no_improve`;
   * the learning rate is 1e-4 in every epoch;
   * the only non-finite batch loss is epoch 1, batch 1.
6. **Aggregation recomputed independently** from the per-run predictions (not from `metrics.json`) and compared with
   the summaries.
7. **Bitwise re-run:** Trento seed 430 and Augsburg seed 431 re-trained from scratch into `experiments/_verify/`;
   metrics and predictions must be bitwise identical to the campaign runs.
8. **Separation audit:** no clean summary references a diagnostic path, and vice versa.

`results/validation_report.json` records every check and its outcome. Phase 5 reporting only proceeds if all pass.

## 10. New files needed for Phase 4C (for your approval; no existing file changes)

| File | Purpose |
|---|---|
| `scripts/preflight.py` | Gate 0 checks; writes `experiments/campaign_manifest.json` |
| `scripts/run_campaign.py` | runs the blocks in Section 3 order via `training.experiment.run_experiment`; enforces frozen hashes and the halt conditions in Section 5.3; supports `--pilot` (Trento seed 430 only) |
| `scripts/aggregate_runs.py` | Section 8 summaries |
| `scripts/compare_to_paper.py` | `results/comparison.md` |
| `scripts/validate_results.py` | Section 9 checks |
| `tests/test_campaign_tools.py` | synthetic run directories: aggregation maths, mixed-protocol refusal, inventory, halt conditions, separation |

`main.py`, `training/`, `datasets/`, `models/` and the configs stay unchanged.

## 11. Risks

| Risk | Mitigation |
|---|---|
| Long Berlin runs (up to about 3.5 h each in the worst case) interrupted by sleep, updates or power loss | AC power, sleep disabled; deterministic restart from scratch; completed runs skipped |
| Laptop thermal throttling slows the campaign | Affects time only, not results (determinism verified); times are informational |
| GPU shared with the display or other applications (2.1 GB in use now) | Need is under 1 GB; pre-flight checks free memory |
| Configuration drift between runs | Hashes frozen at pre-flight; per-run hash check; halt on mismatch |
| Energy overflow (`log(sum(exp))`) producing persistent NaN | Halt condition (non-finite count ≠ 1); reported, not "fixed" |
| Results differing from the paper | Reported honestly, with no tuning. Known contributors: unrecoverable authors' augmentation draws, input-file and protocol differences, the released code's Augsburg/Berlin pipeline being unknown, framework drift |
| Validation set includes augmented copies (approved), so validation accuracy is optimistic | Used only for selection and stopping; never reported as a result |
| Mixing diagnostic and clean results | Separate subtrees, protocol-filtered aggregation that refuses mixtures, separation audit |
| Concurrent invocations on the same output tree | Strictly sequential campaign runner; documented rule |
| Disk usage | About 0.9 GB total vs. 213 GB free |

## 12. Decisions requested

1. Approve this plan, including the new files in Section 10.
2. **Gate 1 pilot:** pause after Trento clean seed 430 for your review (recommended), or run uninterrupted after
   pre-flight.
3. **Progress cadence after the pilot:** automatic continuation with a note per dataset block, halting only on the
   conditions in Section 5.3 (recommended), or a pause for approval after every block.

**Decisions taken (2026-11-30):**
1. Plan approved, including Section 10.
2. Pilot gate kept: pause after Trento clean seed 430.
3. Automatic continuation after pilot approval, with a progress report per dataset block and a stop on any halt
   condition.

---

## 13. Post-pilot amendment: Group B secondary analysis (decided for Trento; Trento implemented and executed)

### 13.1 Decision record

| | |
|---|---|
| Date | 2026-11-30, **after** the Gate 1 pilot (`docs/PHASE4C_PILOT_REPORT.md`) |
| Decision | **Option C**: keep the pre-registered released-code protocol (Group A) unchanged as the primary headline; add a separate secondary analysis (Group B) following the paper's Algorithm 1 (500 epochs, final-epoch model) |
| Trigger | validation-side evidence: fused validation accuracy saturates at 100% at epoch 6, which freezes the released strict-`>` checkpoint selection |
| Integrity notes | Decided after one test result had been seen, so it is recorded as a post-pilot decision. Group A is **not** modified. The pilot run is kept unchanged and is not re-run. Group B is never used to select, replace or adjust Group A results. Test accuracy is used for nothing except reporting. |

### 13.2 Groups and exact differences

| | Group A (primary, pre-registered) | Group B (secondary, post-pilot) |
|---|---|---|
| Runs | 30 clean + 10 Trento diagnostic (1 done: the pilot) | 30 clean: Trento, Augsburg, Berlin × seeds 430–439 |
| Data, splits, augmentation (`aug_seed` 430), model, losses, Adam 1e-4 / 1e-5, batch 64, grad accumulation ×3, validation each epoch | released / approved | **identical** |
| Maximum epochs | 500 | 500 |
| Early stopping | patience 20 (released) | **none**: always 500 epochs (paper Algorithm 1) |
| Checkpoint evaluated | `model_best.pt`: first epoch with maximum fused validation accuracy (released) | **final epoch (500)**, i.e. `checkpoint.pt` after epoch 500 (paper Algorithm 1). No best-validation selection; `model_best.pt` is not written. |
| LR scheduler | ReduceLROnPlateau(max, 50, 0.3), inert (released) | **see 13.3; recommended: none (constant LR 1e-4)** |
| Validation set | used for early stopping and selection | computed and logged every epoch for transparency; **not used for any decision** |
| Output tree | `experiments/<dataset>/fixed_split/…` | `experiments/secondary_500ep/<dataset>/fixed_split/…` (separate root) |
| Summaries | `results/{dataset}_summary.json`, `results/comparison.md` | `results/secondary_500ep/{dataset}_summary.json`, `results/comparison_secondary_500ep.md` |
| Role | headline | secondary analysis only; never merged with, substituted for, or used to adjust Group A |

**Group B vs. the paper:** it follows Algorithm 1's training length and inference on the final model. It still uses
the code-only mechanics that were **active** in released runs (gradient accumulation ×3, augmentation, fixed energy
fusion, ranking loss), exactly as Group A does. **Group B vs. the released code:** no early stopping; final-epoch
evaluation; scheduler per 13.3.

### 13.3 The scheduler question

**1. Will the scheduler remain enabled?**
* Proposed: **no**. Group B uses a constant LR of 1e-4 (`lr_scheduler.type: none`).
* The alternative, keeping `ReduceLROnPlateau(max, 50, 0.3)`, is analysed below so you can choose.

**2. What happens to the LR after validation saturates, if the scheduler is kept?**
* Without early stopping, the scheduler is **no longer inert**.
* Once validation accuracy reaches 100%, nothing can exceed the best value: the relative threshold requires
  `m > 1.0 · (1 + 1e-4)`. Every later epoch is therefore a bad epoch, and the LR is multiplied by 0.3 every 51 epochs
  (`cooldown 0`, counter reset after each reduction). It stops decaying only when a step would be smaller than
  `eps = 1e-8`.
* Simulated with the real torch 2.14 scheduler on the pilot's actual validation trajectory (epochs 1–26 from
  `train_log.csv`, then 100%, a stated assumption):

  | Epoch | 57 | 108 | 159 | 210 | 261 | 312 | 363 | 414 → 500 |
  |---|---|---|---|---|---|---|---|---|
  | LR | 3.0e-5 | 9.0e-6 | 2.7e-6 | 8.1e-7 | 2.4e-7 | 7.3e-8 | 2.2e-8 | 6.6e-9 |

* The final LR would be **15,242× smaller** than 1e-4, and only 107 of 500 epochs would train at LR ≥ 1e-5.
* The schedule depends on the epoch at which validation saturates, so it would differ between runs and datasets.

**3. Is keeping it a released-code mechanic rather than a paper choice?**
* Yes. The paper states only α = 1e-4 and no schedule; the scheduler exists only in the released code.
* In the released code, though, it **never acts**: early stopping (20) always ends training before its patience (50)
  runs out (audit H.6, re-verified on the pilot). In every released run the effective LR is constant at 1e-4.
* Keeping it in Group B would therefore produce an LR decay that **neither source ever exhibits**. It would only
  appear because we removed early stopping.

**4. Which variant is more defensible?** **Constant LR 1e-4 (scheduler disabled).**
* It is what the paper states (α = 1e-4, no schedule).
* It equals the **effective** LR of every released-code run, so Group B differs from Group A only in the two
  intended respects: training length and which checkpoint is evaluated.
* The scheduler-on variant would introduce a third, unintended change: a large, run-dependent LR decay with no
  support in either source.
* Disabling a component that was inert in all released runs changes no behaviour the authors' code actually
  showed. Activating it would.
* No other hyperparameter changes in Group B.

### 13.4 Built-in integrity check between the groups

For any seed and dataset, Group B's first `E_A` epochs (where `E_A` is the length of the corresponding Group A run)
must reproduce Group A's `train_log.csv` **exactly**: losses, validation metrics, counters and LR. The reason:
* both groups use identical data, seeds and RNG consumption;
* Group A's scheduler can never fire before its epoch 51;
* Group A stops at or before then.

`validate_results.py` will assert this for every pair. It proves that Group B differs from Group A only after
Group A's stopping point.

### 13.5 Implementation needed (on approval; defaults keep Group A bit-for-bit unchanged)

| File | Change |
|---|---|
| `training/optimizer.py` | `lr_scheduler.type: none` → no scheduler |
| `training/trainer.py` | `early_stop_patience: null` → no early stopping. `checkpoint_selection: final_epoch` → `model_best.pt` is not written. The improvement counter is still computed and logged. |
| `training/experiment.py` | evaluate `checkpoint.pt` (final epoch) when `checkpoint_selection: final_epoch`; record scheduler type and selection mode in `metrics.json` |
| `configs/secondary/{trento,augsburg,berlin}_500ep.yaml` (new) | `base:` the clean config, overriding only `experiment.output_root: experiments/secondary_500ep`, `train.early_stop_patience: null`, `train.lr_scheduler: {type: none}`, `train.checkpoint_selection: final_epoch` |
| campaign tools | add the three Group B groups (kind `secondary`): separate summaries and comparison file; B halt conditions (`epochs_run == 500`, `stop_reason == max_epochs`, constant LR, 1 non-finite batch loss, coverage, metric recomputation); pre-flight keeps the four frozen Group A hashes and freezes three new ones; the 13.4 cross-check in validation |
| tests | B-mode trainer (no stop, constant LR, final checkpoint evaluated, no `model_best`); defaults unchanged (the Phase 4B bit-for-bit equivalence tests must still pass); campaign tools for the B groups |

**Group A config files are not touched**, so their frozen hashes, and the completed pilot, stay valid.

### 13.6 Revised campaign structure and order

1. Re-run pre-flight. Group A hashes must equal the frozen ones; Group B hashes are frozen.
2. **Group A remainder:** Trento clean 431–439 → Augsburg clean 430–439 → Berlin clean 430–439 → Trento diagnostic
   430–439 (39 runs).
3. **Group B:** Trento 430–439 → Augsburg 430–439 → Berlin 430–439 (30 runs).
4. Progress report after each block; stop on any halt condition.
5. Aggregation, comparison and independent validation for each group separately, then the final report.

### 13.7 Revised resource estimates

**Basis:**
* Trento: the pilot's measured 3.49 s per epoch, including validation and per-epoch checkpointing.
* Augsburg and Berlin: the Phase 4A steady-state benchmark (3.8 / 13.8 s per epoch) as the lower bound, and the
  Phase 4B one-epoch smoke runs (4.7 / 24.5 s) as the upper bound.
* Evaluation: measured, 8–26 s and about 3.9 min for Berlin.
* Epoch counts for Group A are not knowable in advance. The Trento pilot stopped at 26 epochs; the other datasets
  may differ.

| | Per run | 10 runs |
|---|---|---|
| **Group A**, Trento clean (pilot-like, ~26 epochs) | ~1.7 min | ~0.3 h (9 remaining) |
| **Group A**, Augsburg / Berlin / diagnostic | 21 epochs .. 500 epochs (Section 6.2) | about 2.9 h .. 49 h combined (unchanged bounds) |
| **Group B**, Trento (500 epochs) | ~29 min | ~4.9 h |
| **Group B**, Augsburg (500 epochs) | ~32–39 min | ~5.3–6.6 h |
| **Group B**, Berlin (500 epochs) | ~1.9–3.4 h | ~19.5–34 h |
| **Group B total** | | **~30–46 h** |

**Other resources:**
* Disk: Group B runs keep only `checkpoint.pt` (≈11 MB) and predictions, about 0.35 GB for 30 runs. Overall
  campaign use stays under 1.5 GB.
* GPU memory: unchanged, below 0.25 GB.
* The machine must stay on AC power without sleeping during Group B. The Berlin Group B block alone may take more
  than a day; interruptions restart only the affected run.

### 13.8 Decisions requested

1. Approve Group B as specified in 13.2.
2. **Scheduler in Group B:** disabled, constant LR 1e-4 (recommended, 13.3); or retained (released mechanic, which
   activates the decay shown above).
3. Approve the implementation in 13.5 and the order in 13.6.

**Outcome (Trento):** the user's Trento campaign instruction settled decisions 1 and 2 for Trento. Group B is
approved, with the scheduler disabled and a constant LR of 1e-4. The scope was then narrowed: **finish Trento Group B
before starting Augsburg or Berlin.** Group B for Augsburg and Berlin is not yet decided or implemented.

### 13.9 Implementation status (Trento)

Implemented, tested and committed (`20fd3a2`); executed on 2026-12-01 (Section 15). Differences from the 13.5 plan
are **scope only**:

| 13.5 item | Implemented |
|---|---|
| `training/optimizer.py` | `lr_scheduler.type: none` → `build_scheduler` returns `None`. Any type other than `reduce_on_plateau` or `none` is rejected. |
| `training/trainer.py` | `early_stop_patience: null` → no early stopping. With `scheduler=None` there is no scheduler step. With `checkpoint_selection: final_epoch`, `model_best.pt` is never written. The improvement counter is still computed and logged, and the scheduler-counter log column is empty. `group_b_options` is added to the training record **only** when a Group B option is active, so Group A's record keys are unchanged. |
| `training/experiment.py` | With `final_epoch`, the run evaluates `checkpoint.pt`. It fails loudly if that checkpoint is not the last epoch or if `model_best.pt` exists. |
| configs | **Only** `configs/secondary/trento_500ep.yaml`, which overrides exactly the four keys listed in 13.5. A test asserts that the flattened config differs from `configs/trento.yaml` in exactly those four keys. Augsburg/Berlin Group B configs are **not** created. |
| campaign tools | One new group, `trento_500ep` (kind `secondary`), in `scripts/run_campaign.py`. Pre-flight keeps the four frozen Group A hashes and freezes **one** new hash. A previously frozen hash must be unchanged; a new group is frozen on first pre-flight. The runner refuses a group whose hash is not frozen. Group B halt conditions: exactly 500 epochs with `stop_reason == max_epochs`, constant LR, the Group B options recorded, and no `model_best.pt`. Group B summaries and comparison go in separate files. Validation evaluates `checkpoint.pt` and adds the 13.4 A/B cross-check (`ab_crosscheck`). |
| tests | `tests/test_group_b.py`, plus updates to `tests/test_campaign_tools.py`. |

**Launch command: `python scripts/run_campaign.py --blocks trento_500ep`.** The runner's default `--blocks` is
*every* defined group, which would include Augsburg and Berlin clean, so the block must always be named explicitly.

**Verified before commit (2026-12-01):**
* All four Group A config hashes equal the frozen ones:
  * Trento clean `39c27a76…`
  * Augsburg clean `1da1feb0…`
  * Berlin clean `fc9f7d1a…`
  * Trento diagnostic `21b8266f…`
* Group B config hash: `401705f2f86bd579…`.
* `results/trento_summary.json`, `results/trento_released_code_diagnostic_summary.json` and `results/comparison.md`
  regenerate **byte-identically** from the stored Group A predictions with the modified aggregation and comparison
  code.
* Full test suite: **187 passed, 0 failed, 0 skipped** (4 min 18 s). This includes:
  * the Phase 4B bit-for-bit reference-loop equivalence tests, which use the default (Group A) path;
  * a synthetic Group B run of exactly 500 epochs at constant LR, which writes no `model_best.pt` and whose
    `checkpoint.pt` holds the epoch-500 weights;
  * a check that Group B's first E_A epochs reproduce the Group A log and weights;
  * final-epoch evaluation, separate output tree, restart/skip/never-overwrite, and tool checks.

`results/trento_campaign_report.md` (Report C) states that Group B "does not exist yet". That record was correct when
the Group A campaign ran. It is a generated Group A output and is deliberately left unchanged.

---

## 14. Trento campaign execution record (2026-11-30)

| Step | Outcome |
|---|---|
| Inspection | One completed run before the campaign (pilot, clean seed 430, hash `39c27a76…`), preserved and skipped. Group B confirmed **not implemented** (13.5 items absent); not started. |
| Campaign-tool change before the runs | A run that fails post-run validation is renamed `seed_<n>.invalid-<k>` (files kept, completion status removed). Tested (`tests/test_campaign_tools.py`); never triggered. |
| Diagnostic pipeline verification | `test_released_diagnostic_matches_original_chain`, `test_released_diagnostic_augmentation_matches_original`, `test_E_released_diagnostic_index_pipeline_equals_original`, `test_clean_and_diagnostic_are_separate`: all pass |
| Pre-flight | passed 8/8: 167 tests, exact parameter counts, max \|Δ\| = 0 vs. original, dataset report byte-identical, frozen hashes unchanged, isolation, CUDA device |
| Group A clean | 10/10 complete (9 new + pilot); all halt checks passed; wall clock 15 min 57 s for the 9 new runs (pilot: 1 min 40 s) |
| Group A diagnostic | 10/10 complete; all halt checks passed; wall clock 24 min 42 s |
| Group B | not run (not implemented at the time of this record; implemented afterwards for Trento, Section 13.9) |
| Independent validation | `results/validation_report_trento.json`: **140/140 checks passed**: full-set checkpoint re-predictions; bitwise re-trains of clean 431 and diagnostic 430 |
| Reports | `results/trento_summary.json`, `results/trento_released_code_diagnostic_summary.json`, `results/comparison.md`, `results/trento_campaign_report.md` (generator: `scripts/trento_campaign_report.py`) |

| Trento (fixed Table-4 test pixels) | OA (%) | AA (%) | Kappa (×100) |
|---|---|---|---|
| Paper, Table 8 | 99.76 ± 0.09 | 99.58 ± 0.15 | 99.69 ± 0.11 |
| Group A clean (headline) | 97.06 ± 1.18 | 95.89 ± 1.07 | 96.07 ± 1.56 |
| Group A diagnostic (leakage-affected) | 99.56 ± 0.15 | 99.30 ± 0.25 | 99.41 ± 0.20 |
| Group B | not run at the time (Section 15) | not run at the time | not run at the time |

---

## 15. Trento Group B execution record (2026-12-01)

| Step | Outcome |
|---|---|
| Code | Commit `20fd3a2` (Group B implementation; 187 tests passed before the commit) |
| Pre-flight | Passed 8/8 on `20fd3a2`: 187 tests, exact parameter counts, max \|Δ\| = 0 vs. original, dataset report byte-identical, all four Group A hashes unchanged, Group B hash `401705f2f86bd579…` frozen, all group subtrees disjoint, environment OK. The manifest was backed up first to `experiments/_preflight/campaign_manifest.before_groupB_20261201.json`. |
| Campaign | `python scripts/run_campaign.py --blocks trento_500ep`, seeds 430–439, sequential, one GPU process. 10/10 complete, all per-run halt checks passed, no halt. Wall clock 6 h 05 min (10:40–16:45 IST); 36.3 min training per run on average. Console log: `experiments/_progress/trento_groupB_console.log`. |
| Per-run facts | Every run: exactly 500 epochs (`stop_reason = max_epochs`); LR 1e-4 at every epoch (0 reductions); no scheduler, no early stopping; final-epoch `checkpoint.pt` evaluated; no `model_best.pt` written; all 29,395 fixed test pixels evaluated exactly once. |
| Independent validation | `results/secondary_500ep/validation_report_trento_500ep.json`: **64/64 checks passed**. These cover inventory, mask identity, hashes, coverage, metric recomputation, full-set re-prediction from `checkpoint.pt`, training logs, aggregation and separation. The 13.4 A/B cross-check passed for all 10 seeds: Group B epochs 1–E_A (E_A = 25–28) are identical to the Group A log. |
| Reports | `results/secondary_500ep/trento_summary.json`, `results/comparison_secondary_500ep.md`, `results/secondary_500ep/trento_group_b_report.md` (generator: `scripts/trento_group_b_report.py`) |
| Reproducibility of reports | Regenerated from the saved outputs into a temporary directory, the following are byte-identical to the committed files: all three Group B files (summary, comparison, report); the Group A summaries; and `comparison.md`. The re-run validation report is identical apart from its timestamp. `results/trento_campaign_report.md` is byte-identical when regenerated against the Group-A-era manifest (the backup above). Against the current manifest it differs in exactly one field, the code commit it prints (`20fd3a2` instead of `65bed94`). The generator reads that commit from the manifest, and the Group B pre-flight correctly updated it. The committed Group A report is left unchanged. |

| Trento (fixed Table-4 test pixels; 10 runs; mean ± sample std) | OA (%) | AA (%) | Kappa (×100) | Roads (%) |
|---|---|---|---|---|
| Paper, Table 8 | 99.76 ± 0.09 | 99.58 ± 0.15 | 99.69 ± 0.11 | 99.18 |
| Group A clean (headline) | 97.06 ± 1.18 | 95.89 ± 1.07 | 96.07 ± 1.56 | 85.26 ± 5.82 |
| Group A diagnostic (leakage-affected) | 99.56 ± 0.15 | 99.30 ± 0.25 | 99.41 ± 0.20 | 97.90 ± 1.00 |
| **Group B** (500 epochs, constant LR, final epoch) | **97.94 ± 0.21** | **96.70 ± 0.43** | **97.25 ± 0.28** | **86.52 ± 2.52** |

**Findings and their limits:**
1. **Group B improves on Group A clean:** OA +0.89, AA +0.82, Kappa +1.17. OA is higher on 9 of 10 seeds, and the OA
   std falls from 1.18 to 0.21. This is descriptive; no significance test was pre-registered.
2. **Group B remains below the paper:** OA −1.82, AA −2.88, Kappa −2.44. The best single run reaches 98.31 OA.
3. **Roads remains the weakest clean-split class** in both Group A clean and Group B.
4. **Training length and the evaluated checkpoint changed together:** 500 epochs, and epoch 500 instead of the
   epoch-5–8 best-validation checkpoint. Their individual effects **cannot be separated** with these runs.
   Validation accuracy is 100% from epochs 5–8 through epoch 500, so it cannot discriminate between the checkpoints.
5. **The diagnostic result does not prove that data leakage alone explains the paper's result.** The diagnostic
   differs from the clean groups in its training pixels (a larger set that overlaps the test pixels) and in
   training length (29–48 epochs), as well as in leakage.

---

## 16. Group C: released augment-before-split pipeline + 500-epoch final-epoch training (Trento)

### 16.1 Purpose and decision record

| | |
|---|---|
| Date | 2026-12-01, **after** the Trento Group A and Group B results were known |
| Requested by | the user, as an additional controlled experiment |
| Question | Does the released Trento data pipeline (augment-before-split) give substantially higher test performance than the clean split **when training duration and checkpoint selection are held constant**? |
| Why it is needed | The Group A diagnostic−clean difference confounds the data pipeline with training length: the diagnostic runs 29–48 epochs and the clean runs 25–28, with different best epochs (`docs/DEVIATIONS.md`, "Diagnostic validation does not saturate"). Group B fixed the training protocol only for the clean pipeline. Group C applies the same protocol to the diagnostic pipeline, so B vs. C differ **only in the data pipeline**. |
| Integrity | Post-hoc, secondary analysis. It never replaces, selects or adjusts Group A or B. Test results are used only for reporting. It **cannot** establish how the paper's numbers were produced; the paper's exact evaluation split must still be established from its methodology or the authors' code. |

### 16.2 Definition

| | Group B | **Group C** | Group A diagnostic |
|---|---|---|---|
| Data pipeline | fixed split, then ×3 augmentation | **released: ×3 augmentation of all 30,214 labelled pixels, then the released split** (audit H.2 R1–R10) | same as C |
| Training | 500 epochs, constant LR 1e-4, no scheduler, no early stopping | **same as B** | released (early stop 20, inert scheduler) |
| Evaluated checkpoint | final epoch (500) | **final epoch (500)** | best-validation (`model_best.pt`) |
| Evaluated pixels | 29,395 fixed Table-4 test pixels (`test`) | **the same 29,395 (`test_fixed`)**, plus all 30,214 labelled (`eval_all_labelled`) | same as C |
| Config | `configs/secondary/trento_500ep.yaml` | **`configs/secondary/trento_diagnostic_500ep.yaml`**: `base: ../trento_repo_protocol.yaml`, overriding exactly `experiment.output_root`, `train.early_stop_patience: null`, `train.lr_scheduler.type: none`, `train.checkpoint_selection: final_epoch` | `configs/trento_repo_protocol.yaml` |

Seeds 430–439. Model, preprocessing (global min-max), augmentation (`aug_seed` 430, ×3, noise 0.02), losses,
Adam 1e-4 / 1e-5, batch 64 and gradient accumulation ×3 are all inherited unchanged.

### 16.3 Verified diagnostic data pipeline (`datasets/repo_protocol.py`, unchanged)

| Step | Exact rule |
|---|---|
| Augmentation | Every labelled pixel (30,214, in row-major order) gets three variants `[original, flip(axis=1)(patch + N(0, 0.02)), rot90(k)]`. They are generated lazily from one stream `RandomState(430)` in the original call order. Sample `s` = pixel `s // 3`, variant `s % 3`. |
| Split | The released (de-shadowed) first `splitTrainTestSet`, per class: `shuffle(random_state=128)` of the 90,642 augmented samples. The first `3 × Table-4 test count` samples form the released "test" set; the rest form the training pool. Then the stratified 20% validation split (`train_test_split(test_size=0.2, random_state=128)`) on the augmented training samples. |
| Pixel identity | Tracked by `pixel_of` / `variant_of` per sample. Augmented copies of one pixel **do** cross the boundaries. Distinct source pixels: train 1,894 (1,965 samples) and validation 486 (492 samples), 2,356 in total (24 in both). Of these, **2,348** also have copies in the released test set, and **2,239 are fixed Table-4 test pixels**. |
| Released "test" | 88,185 augmented samples from 30,206 pixels. **Not evaluated**, neither in the released code's `mainqmf` nor here. |
| Evaluated sets | `test_fixed`: the 29,395 fixed Table-4 test pixels, unaugmented, each exactly once. Its coordinates and labels are identical to the clean/Group B `test` set (verified by test, and per seed in validation). `eval_all_labelled`: all 30,214 labelled pixels, unaugmented, which is what `mainqmf` scores. |
| Group B comparison | Group B trains on the **same numbers of samples** (1,965 training / 492 validation), but from 655 + 164 Table-4 training pixels (three variants each), none of them test pixels. |

So the B−C difference combines (1) leakage of 2,239 test pixels (7.62% of `test_fixed`) into training/validation,
and (2) a training set drawn from about three times as many distinct pixels across the whole scene. These runs
cannot separate the two.

### 16.4 Implementation: standalone and strictly additive

New files only:

| File | Role |
|---|---|
| `configs/secondary/trento_diagnostic_500ep.yaml` | Group C config (16.2) |
| `group_c.py` | Standalone entry point with subcommands `preflight`, `run`, `validate [--repredict]`, `aggregate`, `report`, `prefix-check --seed N` |
| `tests/test_group_c.py` | Group C tests and Group A/B preservation tests |

**No existing code, config or test file was modified.** `group_c.py` *calls* existing public functions:
* `datasets.build_datasets` (the diagnostic pipeline is selected by `experiment.protocol` alone);
* `training.experiment.run_experiment` (the Group B options are driven purely by config);
* helpers in `scripts/run_campaign.py`, `scripts/validate_results.py`, `scripts/aggregate_runs.py` and
  `scripts/preflight.py`.

Group C is **not** registered in `scripts/run_campaign.py`, so `run_campaign.py`, `preflight.py`,
`aggregate_runs.py`, `validate_results.py` and `compare_to_paper.py` behave exactly as before. It keeps its own
manifest, `experiments/secondary_diagnostic_500ep/group_c_manifest.json`. It reads
`experiments/campaign_manifest.json` only to verify that the five frozen Group A/B hashes are unchanged.

| Safeguard | Implementation |
|---|---|
| Pre-flight (`group_c.py preflight`) | Checks, in order: clean tracked tree; full test suite; parameter counts; equivalence with the original; dataset report regenerated byte-identical; the five Group A/B frozen hashes unchanged and Group C absent from `GROUPS`; config = diagnostic + exactly the four overrides, approved settings, seeds 430–439; Group C tree disjoint from all A/B subtrees; environment. Then it **freezes the Group C hash** in its own manifest. |
| Run (`group_c.py run`) | Requires a passed Group C pre-flight at the current HEAD with no tracked changes, and the frozen hash. Seeds run sequentially in one process. Completed runs with the frozen hash are skipped. Interrupted runs restart from scratch (`.partial` → `.partial.failed-k`). A completed run with another hash halts and is never overwritten. A run failing its checks is quarantined (`.invalid-k`, files kept) and halts. |
| Per-run checks | The Group B halt conditions applied to the diagnostic evaluation sets: exactly 500 epochs (`max_epochs`); constant LR; 0 LR reductions; Group B options recorded; no `model_best.pt`; exactly one non-finite batch loss (the released first batch); coverage and class counts of `test_fixed` (29,395) and `eval_all_labelled` (30,214); no duplicate coordinates; metrics recomputed independently. |
| Validation (`group_c.py validate --repredict`) | Inventory; mask identity; hash; independent metrics; coverage against the mask-derived pixel sets; full-set re-prediction from `checkpoint.pt`; training log; **A/C cross-check** (Group C epochs 1–E_A identical to the Group A diagnostic log of the same seed); **population** (Group C `test_fixed` coordinates and labels identical to Group B `test`); aggregation; separation. |
| Weight cross-check | Synthetic, with the actual A-diagnostic and C training sections: weights after E_A epochs are bit-identical (test). On real data, `group_c.py prefix-check --seed N` retrains E_A epochs into `experiments/_verify/secondary_diagnostic_500ep/` and compares with the diagnostic's `checkpoint.pt`. Optional; it trains on the GPU and is not run without approval. |

### 16.5 Expected cost

About 36 min per run, as for Group B (same sample counts and epochs). Evaluation covers 29,395 + 30,214 pixels
instead of 29,395. Total about 6 h for 10 runs.
