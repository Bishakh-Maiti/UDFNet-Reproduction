# Phase 4A: training and evaluation integration audit

Status: **approved 2026-11-30.** Decisions on Section 10:
1. Restart interrupted runs from scratch and skip completed runs; no lossy resume.
2. Run all 10 Trento diagnostic runs (seeds 430–439), kept completely separate.
3. Explicit labels 1..K in the confusion matrix; an absent class raises.
4. Training and inference times are reported for information only.

Implemented in Phase 4B: `docs/PHASE4B_SMOKE_TEST_REPORT.md`.

Baseline: Phase 2 `f1782d5`, Phase 3B `788fbf3`, documentation fix `12626c4`.

Every item is labelled by source:
* **[P]** paper-stated;
* **[C]** released-code behaviour (`UDFNet-Original/main.py`, `main_test.py`, `utils/*.py`);
* **[A]** an approved reproduction decision (Phase 1, 3A);
* **[N]** a new proposal needing approval here.

Measurements in Section 7 come from two read-only scratchpad scripts, `phase4a_benchmark.py` and
`determinism_probe.py`. They use synthetic tensors only: they read no dataset file and write no file.

---

## 1. Original training loop, line by line (`main.py`, `train()`, lines 211–305) [C]

| Step | Original code | Notes |
|---|---|---|
| Seeding | `set_seed(args.seed)`: `random`, `np.random`, `torch` (CPU and CUDA) seeded; `cudnn.deterministic=True`, `cudnn.benchmark=False` | Default seed is 1. No `use_deterministic_algorithms`. |
| Data | `prepare_data_loaders(batch_size=64, test_ratio=0.2)`: cached tensors; stratified 20% validation split (`random_state=128`); `DataLoader(train, 64, shuffle=True)`; `DataLoader(val, 64, shuffle=False)` | `num_workers` defaults to 0 (the `--n_workers` argument is never used). No `drop_last`. |
| Model | `Netqmf(...)` built **on CPU after seeding**; then optimiser, then scheduler, then logger; **then** `model.cuda()` | Weight initialisation consumes the global CPU torch RNG. |
| Optimiser | `Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)` | Weight decay is hard-coded. It is Adam's L2 (coupled) form, applied to every parameter, including BN and `gamma`. |
| Scheduler | `ReduceLROnPlateau(opt, "max", patience=50, verbose=True, factor=0.3)` | Inert (audit H.6). `verbose` no longer exists in torch 2.14. |
| Resume | If `checkpoint.pt` exists, restore epoch, `n_no_improve`, `best_metric`, model, optimiser and scheduler | `History` and `global_step` are **not** saved, so a resumed run differs from an uninterrupted one. |
| History | `History(len(train_loader.dataset))` for HSI and for SAR | New per run; indexed by dataset position (`batch['indexes']`). |
| Epoch start | `model.train()`; `optimizer.zero_grad()` | Discards leftover partially accumulated gradients. |
| Batch order | `RandomSampler` draws **one seed from the global CPU torch RNG** when each epoch's iterator is created | The only RNG used during training (no dropout is applied anywhere). |
| Forward + loss | `model_forward_train`: `tgt − 1`; forward; CE(hsi) + CE(sar) + CE(fused); ranking losses for HSI and SAR (computed **before** the `History` update); `History` updated; `loss = clf + lamb · (rank_hsi + rank_sar)` with `lamb = 1` | The first-batch ranking loss is NaN, with finite gradients (verified in Phase 2). |
| Accumulation | `loss /= 3`; `loss.backward()`; `global_step += 1`; `optimizer.step()` and `zero_grad()` when `global_step % 3 == 0` | `global_step` runs **across** epochs, so step boundaries shift from epoch to epoch. |
| Logged loss | mean of the scaled per-batch losses | NaN for epoch 1 because of the first-batch NaN (logging only). |
| Validation | Every epoch: `model_eval` → `model.eval()`, `no_grad`, argmax of HSI, SAR and fused logits; `accuracy_score` for each; loss = mean over batches of the 3-CE sum | The validation loss is a mean of per-batch means, not weighted by batch size (logging only). |
| Selection | `tuning_metric = hsi_sar_acc` (fused validation accuracy); `scheduler.step(metric)`; improvement if strictly `> best` | |
| Checkpoint | `checkpoint.pt` overwritten every epoch; copied to `model_best.pt` on improvement | The best checkpoint is the **first** epoch reaching the maximum validation accuracy. |
| Early stop | `n_no_improve >= 20` → break | Maximum epochs default to 1000. |
| End | Loss CSVs written; `model_best.pt` loaded; `model.eval()`; `mainqmf(model)` | |
| Evaluation (`main_test.mainqmf`) | Min-max normalisation, float64 padding, every `gt != 0` pixel in row-major order, batch 200, argmax of **fused** logits, +1 → map | Runs without `no_grad` (outputs identical; only memory differs). Scores **all** labelled pixels (defect D3). |
| Metrics | `OA = accuracy_score`; `cm = confusion_matrix`; `AA = mean(diag(cm) / cm.sum(1))`; `Kappa = cohen_kappa_score` | Computed on the flattened map, masked to `actual > 0`. |

**RNG consumption order in the original:**
1. `set_seed`;
2. model initialisation on the CPU torch RNG;
3. one CPU-RNG draw per epoch (sampler seed).

Nothing else in training draws from the global RNGs. Reproducing this order means the same seed gives the same initial weights and the same batch orders as the released code on the same torch version.

## 2. Paper vs. released code vs. reproduction

| Item | Paper [P] | Released code [C] | Reproduction |
|---|---|---|---|
| Optimiser | Adam | Adam (coupled L2 weight decay) | Adam, as released [A] |
| Learning rate | 1e-4 | 1e-4 | 1e-4 |
| Weight decay | 1e-5 | 1e-5 (hard-coded) | 1e-5 |
| Batch size | 64 | 64 | 64 |
| Gradient accumulation | not stated | ×3 (effective 192 samples per update) | ×3 [A] |
| Maximum epochs | 500 | 1000 | **500** [A] |
| Early stopping | not stated | patience 20, fused validation accuracy | patience 20 [A] |
| LR scheduler | not stated | ReduceLROnPlateau(max, 50, 0.3) (inert) | preserved; inert, documented [A] |
| Dropout | not stated | `--dropout 0.1` defined but unused; `nn.Dropout` constructed but unused, so **no dropout** | none (as released) |
| Loss | Eq. 21; γ unstated | 3 × CE + `lamb` · ranking, `lamb = 1` | as released [A] |
| L1 sparsity λ = 0.05 | stated | absent | OFF [A] |
| Fusion weights | learnable α, β (Eq. 16) | fixed `energy / 10`, detached | as released [A] |
| Validation | 20% of the training set | 20% stratified, `random_state=128`, augmented samples | 20% pixel-level, then ×3 [A] |
| Checkpoint selection | not stated | best fused validation accuracy (strict >) | as released |
| Seeds | 430 | 1 | runs 430–439; `aug_seed` 430 [A] |
| Number of runs | 10 (mean ± std; 95% CI for †) | 1 | 10 per dataset [A] |
| Evaluation pixels | test set | all labelled pixels | fixed test pixels (headline) [A]; diagnostic also uses all labelled pixels |
| Metrics | OA, AA, Kappa ×100, per-class | OA, AA, Kappa, per-class | same, plus confusion matrix |
| Hardware / software | RTX 3060 Ti, PyTorch 2.0.0, Python 3.8 | torch 2.1.0+cu118 | RTX 4060 Laptop (8 GB), torch 2.14.1+cu130, Python 3.12 |

## 3. Training integration design (Phase 4B, on approval)

**Files:**
* `utils/seed.py`: verbatim port of `set_seed`.
* `utils/checkpoint.py`: port of `save_checkpoint` / `load_checkpoint`.
* `utils/metrics.py`: OA, AA, Kappa, per-class accuracy, confusion matrix.
* `training/optimizer.py`: `Adam(model.parameters(), lr, weight_decay)` and `ReduceLROnPlateau(mode, patience, factor)`.
* `training/trainer.py`: the training loop.
* `training/evaluation.py`: batched inference and saving predictions.
* `main.py`: entry point.
* `scripts/aggregate_runs.py`, `scripts/compare_to_paper.py`.
* Tests listed in Section 6.

**Unchanged:** `models/`, `training/losses.py`, `datasets/`, and all configs (every training key already exists).

**Per-run procedure, in the released order.** The bundle is built **once per dataset** and reused by all 10 runs. That
is valid because it is deterministic, independent of the run seed (`aug_seed` is fixed), and does not touch any global
RNG; a test will assert this.
1. `set_seed(run_seed)`.
2. `DataLoader(train, 64, shuffle=True)` with no generator (global RNG, as released); `DataLoader(val, 64, shuffle=False)`;
   `num_workers=0`.
3. Model built on CPU → Adam → scheduler → `model.to("cuda")`.
4. `History(len(train))` for HSI and SAR.
5. Epoch loop, transcribed from lines 242–298 with Phase 2's `train_loss` / `eval_loss`:
   * the same `global_step` accumulation;
   * `zero_grad` at each epoch start;
   * validation every epoch;
   * `scheduler.step` before the early-stopping check;
   * strict-`>` best selection;
   * `checkpoint.pt` every epoch and `model_best.pt` on improvement;
   * break at 20 epochs without improvement;
   * stop at 500 epochs.
6. Load `model_best.pt`; `model.eval()`; evaluate.

**The trainer only ever receives the training and validation datasets.** The test set is passed only to the evaluation
function, after training has finished.

**Logging only (no behaviour change):**
* Per epoch: scaled mean training loss, the count of non-finite batch losses, validation loss, the three validation
  accuracies, learning rate, `n_no_improve`, and the best epoch so far.
* Per run, in `metrics.json`: `lr_reductions`, `final_lr`, `stop_reason`, `best_epoch`, `epochs_run`, training and
  test wall-clock time.
* Non-finite losses are **recorded, never acted on** (the first batch is legitimately NaN).

## 4. Evaluation verification

**Prediction:** argmax of the **fused** logits `hsi_sar_logits`, as in `mainqmf`. Batches of 200 under `no_grad`; the
original ran without `no_grad`, which gives the same outputs. Model in eval mode, with BatchNorm using running
statistics.

**Coverage and ordering:**
* Clean protocol: every fixed test pixel, in row-major order, exactly once.
* Diagnostic: (a) every labelled pixel, as `mainqmf` does; (b) the fixed test pixels.
* An assertion checks the prediction count equals the set size and that coordinates are unique.

**Class indexing:**
* Dataset labels run 1..K.
* Training targets are `label − 1`.
* Predictions are `argmax + 1`.
* Metrics compare labels in 1..K.

**Ignored label:** 0 (background) never enters a dataset, so there is nothing to mask.

**Formulas** (released `main_test.py`):

| Metric | Definition |
|---|---|
| OA | `accuracy_score(y, ŷ)` = Σ correct / N |
| Per-class accuracy | `diag(cm) / cm.sum(axis=1)` (recall, i.e. producer's accuracy; the original calls it "user accuracy") |
| AA | mean of per-class accuracy over the K classes |
| Kappa | `cohen_kappa_score(y, ŷ)`, reported ×100 as in the paper |

**Change for robustness [N]:** `confusion_matrix(..., labels=1..K)` so the matrix is always K×K in class order. The
original's implicit label set gives the same matrix whenever every class appears in the test labels, which holds for
all three fixed test sets. A class with no test samples raises an error instead of producing NaN; this cannot happen
here.

**Cross-check:** an independent numpy implementation of all four metrics will be tested against the sklearn-based one,
and against a transcription of `mainqmf`'s metric lines.

**Outputs:** `predictions.npz` (coordinates, `y_true`, fused / HSI / SAR predictions). Every metric can be recomputed
from it, and a test does so.

## 5. Reproducibility protocol

**Runs:**

| Protocol | Runs | Seeds |
|---|---|---|
| Trento clean | 10 | 430–439 |
| Augsburg clean | 10 | 430–439 |
| Berlin clean | 10 | 430–439 |
| Trento released-code diagnostic | **[N] 10** | 430–439 |

All runs use `aug_seed = 430`.

Datasets run sequentially (one process, one dataset bundle in memory at a time). Commands:
* `python main.py --config configs/<dataset>.yaml --seeds 430-439`
* `python main.py --config configs/trento_repo_protocol.yaml --seeds 430-439`

**Layout (git-ignored), `experiments/<dataset>/<protocol>/seed_<n>/`:**
* `config_resolved.yaml`, with local paths redacted;
* `train_log.csv`;
* `checkpoint.pt` (last epoch) and `model_best.pt`;
* `predictions.npz`;
* `metrics.json`, written last, atomically, as the run-completion marker. It includes the hash of the resolved config,
  the test-mask SHA-256, the preprocessing block (audit H.3), and the software and hardware versions.

**Failure recovery [N, recommended]: restart the interrupted run from scratch.**
* Runs take minutes, and a run is deterministic given its seed, so a restart reproduces it exactly.
* Completed runs (valid `metrics.json` with a matching config hash) are skipped.
* The released resume logic is **not** reproduced: it silently resets `History` and `global_step`, so a resumed run
  would differ from an uninterrupted one.

**Aggregation (committed results):**
* `scripts/aggregate_runs.py` → `results/<dataset>_summary.json`: per-run OA, AA, Kappa ×100 and per-class accuracy,
  plus mean, std (ddof = 1, as approved) and std (ddof = 0), best epochs and times.
* `scripts/compare_to_paper.py` → `results/comparison.md`: published (Tables 5, 6, 8) vs. reproduced mean ± std and
  absolute difference, for OA, AA, Kappa and every class. No accuracy-based success claims.
* The diagnostic is reported in a separate section.

**Determinism.**
* The released setting (`cudnn.deterministic=True`, `benchmark=False`, no `use_deterministic_algorithms`) is kept.
* The probe found **no** op in UDFNet's forward or backward without a deterministic CUDA implementation.
* Two identical forward + backward passes gave bitwise-identical gradients.
* Multi-epoch, same-seed bitwise reproducibility will be verified in the Phase 4B smoke test (Section 8, item 7).

## 6. Dataset integration checks

* All three clean bundles (Phase 3B) give items with the original keys `HSI`, `SAR`, `labels` (1..K), `indexes`
  (dataset position), matching `CustomDataset`. `indexes` feeds `History`, as in the original.
* Training and validation datasets come from the approved ×3 protocol; the test set is never passed to the trainer.
  An API-level guard plus a test enforce this.
* The diagnostic is a separate config, bundle type and output directory (`.../released_code_intended/...`), and is
  never aggregated with clean results.
* **Leakage:** none can be introduced in Phase 4, because the trainer receives no test data. Phase 3 tests already
  prove the clean train/validation/test pixel sets are disjoint.
* **RNG hygiene:** a test asserts that building the bundles and iterating their items leaves the global torch, numpy
  and Python RNG states untouched, so seeded shuffles and initialisation match the released order.

## 7. Computational feasibility (measured, synthetic tensors, RTX 4060 Laptop 8 GB)

| | Trento | Augsburg | Berlin |
|---|---|---|---|
| Training step (bs 64, forward + loss incl. History + backward, optimiser every 3) | 80.8 ms | 77.7 ms | 65.2 ms |
| Data loading per training batch (64, lazy ×3) | 24.4 ms | 40.2 ms | 49.8 ms |
| Evaluation forward (bs 200, `no_grad`) | 25.8 ms | 25.2 ms | 25.3 ms |
| Peak GPU memory (training / evaluation) | 216 / 178 MiB | 219 / 192 MiB | 222 / 200 MiB |
| Batches per epoch (training / validation) | 31 / 8 | 29 / 8 | 106 / 27 |
| **Estimated epoch time** | **3.5 s** | **3.8 s** | **13.8 s** |
| Test inference (batches of 200) | 147 batches, ~0.1 min | 388 batches, ~0.4 min | 2,310 batches, ~2.8 min |
| One run: 21 epochs (earliest stop) .. 500 epochs (cap) | 1.2 .. 29 min | 1.3 .. 32 min | 4.8 .. 115 min |
| Host memory (dataset bundle) | ~0.1 GB | ~0.2 GB | ~0.9 GB (peak ~2.5 GB during build) |

**Basis.** The epoch estimate is: training batches × (step + loading) + validation batches × (forward + loading). It
excludes checkpoint I/O, about 11 MB per epoch, which is negligible. The number of epochs is **unknown** before
training: early stopping ends a run somewhere between 21 and 500 epochs.

**Plausibility cross-check (an inference, not a prediction).** Dividing the paper's Table 10 training times (285 / 385 /
1,439 s, on an RTX 3060 Ti) by our per-epoch estimates gives about 80 / 100 / 105 epochs. On that basis a full
10-run campaign would take roughly 1 / 1 / 4.3 hours, about 6.5 hours in total. The bounds are about 0.7 hours (all
runs stop at 21 epochs) and about 30 hours (all runs reach 500).

**Sequential execution: feasible.** GPU memory is under 0.25 GiB of 8 GiB, and host memory is dominated by the Berlin
bundle.

**Bottlenecks:**
* Python-side patch extraction in the main process (`num_workers=0`, as released). It accounts for about 40% of Berlin
  epoch time and most of its 2.8-minute test inference.
* The `History` / ranking loss forces a GPU→CPU synchronisation every batch, as released.
* Neither changes results, and neither is planned to be optimised.

## 8. Phase 4B smoke-test plan

1. **Seed port:** after `set_seed(s)`, our port and the original `utils/utils.set_seed` (compiled read-only) leave
   identical `random`, numpy, torch-CPU and CUDA RNG states.
2. **Reference-loop equivalence (CUDA, synthetic data, 2 epochs).**
   * Reference: a verbatim transcription of `main.py` lines 212–298, using the **original** `Netqmf`,
     `model_forward_train`, `model_eval`, `rank_loss`, `History` and `set_seed` (compiled read-only; `train()` itself
     cannot run because it is hard-wired to Trento caches).
   * Ours: the trainer.
   * Must be bitwise identical: final parameters, optimiser state, `best_metric`, `n_no_improve`, `History` arrays and
     the per-epoch validation metrics.
3. **Scheduler and early stopping (audit H.6):** a synthetic accuracy sequence gives identical counters, a stop after
   20 epochs without improvement, and an unchanged learning rate.
4. **Accumulation semantics:** a step every 3 batches on a global counter, leftovers discarded at epoch start; checked
   with batch counts that are not multiples of 3 (Trento 31, Augsburg 29, Berlin 106 batches per epoch).
5. **Metrics:** sklearn, numpy and a `mainqmf` transcription agree on synthetic and edge-case confusions. Kappa ×100.
   K×K ordering.
6. **One epoch per dataset (real data, clean protocol), checking that:**
   * every parameter except the dead `alpha` receives a gradient;
   * the optimiser changes the parameters;
   * a first-batch NaN loss is recorded and training continues;
   * a checkpoint save/load round trip gives identical evaluation outputs;
   * the metrics recomputed from `predictions.npz` are identical;
   * the test set is never seen by the trainer.
7. **Determinism:** Trento, 3 epochs, the same seed twice gives identical weights and metrics; a different seed gives
   different ones.
8. **Diagnostic:** one Trento epoch, evaluated on both evaluation sets, written to its own directory.
9. **RNG hygiene:** building a bundle and iterating its items leaves the global RNG states unchanged.

Only after all smoke tests pass, and you approve, would the full Phase 5 campaign start.

## 9. Risks

| Risk | Mitigation |
|---|---|
| Different RNG consumption order changes shuffles or initialisation compared with the released code | Exact released order; RNG-hygiene test; reference-loop equivalence test |
| Treating the first-batch NaN loss as a failure | Recorded only; tested |
| Accumulation-boundary drift across epochs | Global step counter as released; tested against the reference loop |
| Energy overflow (`log(sum(exp))` with logits above ~88) making losses non-finite | Behaviour preserved; non-finite counts logged; reported if it ever happens |
| Silent test-set use during training or selection | Trainer API has no test argument; test asserts it |
| Interrupted runs | Restart from scratch (deterministic); completion marker |
| Framework drift (torch 2.0/2.1 → 2.14) | Documented; agreement with the paper can only be statistical |
| Berlin memory during build (about 2.5 GB peak) | One dataset in memory at a time; sequential execution |
| Validation includes augmented copies, which makes validation accuracy optimistic | Approved (Decision A); used only for selection and stopping, never reported as a result |

## 10. Unresolved questions (for your decision)

1. **[N] Failure recovery.** Recommended: restart interrupted runs from scratch and skip completed ones. The
   alternative is to port the released lossy resume, which resets `History` and `global_step`.
2. **[N] Number of diagnostic runs.** Recommended: 10 (seeds 430–439) for a like-for-like comparison with the clean
   Trento results; about 1 hour extra.
3. **[N] Explicit `labels=1..K` in the confusion matrix.** It gives the same result as the original on these test sets,
   and errors instead of producing NaN if a class were ever absent.
4. **Confirmation:** the paper's training times (Table 10) and our times are reported for information only, since the
   hardware differs.

No other new decisions are needed: every other training setting is either released-code behaviour or already approved.
