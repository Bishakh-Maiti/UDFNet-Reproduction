# Deviations, inferences and preserved quirks

Every place where this reproduction differs from the released code, or fills a gap neither the paper nor the code
specifies. Labels: **[impl]** implementation-only, numerically identical; **[protocol]** required by the approved
protocol; **[inference]** a documented choice where the sources are silent; **[preserved]** a released-code quirk
kept on purpose. Audit references point to `docs/PHASE1_AUDIT.md`.

## Architecture (Phase 2) — verified bit-identical to the original

| Item | Label | Detail |
|---|---|---|
| `INF` mask created on the input's device instead of `.cuda()` | [impl] | Same float32 values; allows CPU execution. |
| `CrissCrossAttention` defined once (original defines it twice, identically) | [impl] | — |
| Unused original classes not ported (`Dropout`, `LayerNorm`, `conv3x3`) | [impl] | `Netqmf` never instantiates them. |
| `History` / ranking loss move tensors to the confidences' device instead of `.cuda()` | [impl] | Verified identical. |
| Block-2 Bottleneck has a 1-channel bottleneck (`expansion=planes`) | [preserved] | Part of the model that reproduces Table 9. |
| `alpha` parameter + `ens` computation are dead code (no gradient) | [preserved] | 2 parameters; included in the counts. |
| `CrissCrossAttention(128)` hard-coded to 128 channels | [preserved] | Equals `hidden_size` in every configuration. |
| Energy computed as `log(sum(exp(.)))`, not `logsumexp` | [preserved] | Identical below \|logit\| ≈ 88; overflows above. |
| Classifier constructs an unused `nn.Dropout` | [preserved] | No parameters. |
| Paper-text CCA (multi-head, positional encodings, √d_k, LayerNorm) not implemented | decision | Not in the released code or Fig. 2 (audit Sec. C). |
| Learnable α/β fusion (Eq. 16) not implemented | decision | Released code uses fixed energy/10 (audit Sec. C). |

Evidence: `scripts/verify_against_original.py` → `results/equivalence_report.json`. Max absolute difference 0 for
outputs (eval and train mode), gradients, BN running statistics, training losses, `History` state and MACs on all
three datasets.

## Training losses

| Item | Label | Detail |
|---|---|---|
| First-batch ranking loss is NaN | [preserved] | On the very first batch every cumulative loss is 0, so the min-max normalisation in `History` is 0/0. The total loss value is NaN, but gradients are finite because `clamp_min`'s backward is 0 where its input is NaN. Confirmed identical in the original. The trainer records non-finite loss values and does not alter behaviour. Found during Phase 2 (not in the Phase 1 audit). |
| L1 sparsity term (AsyFFNet, λ = 0.05) | decision | OFF by default. When enabled: AsyFFNet's exact slice selection; placement inferred as "added to the loss before gradient-accumulation scaling". |
| Ranking-loss weight = 1 | [inference] | Released `lamb = 1`; the paper's γ is unspecified. |

## Training and evaluation (Phase 4; `docs/PHASE4A_TRAINING_AUDIT.md`, `docs/PHASE4B_SMOKE_TEST_REPORT.md`)

Verified bit-for-bit against a transcription of the released `train()` loop built from the original functions
(`tests/test_trainer_equivalence.py`).

| Item | Label | Detail |
|---|---|---|
| `max_epochs = 500`, seeds 430–439 | [inference] | Paper: 500 epochs, seed 430, 10 runs (seeds unspecified). Released defaults: 1000 epochs, seed 1. |
| Training-loop order, gradient accumulation ×3 (global step counter, epoch-start `zero_grad`), early stopping 20, best = first epoch with maximum fused validation accuracy | [preserved] | Equivalent to the released loop, including RNG consumption: `set_seed` → model built on CPU → one sampler draw per epoch. |
| `ReduceLROnPlateau(max, 50, 0.3)` without `verbose` | [preserved]/[impl] | Inert: it can never fire before early stopping (patience 20), so the LR stays 1e-4 for every run (audit H.6; re-verified in Phase 4B). `verbose` no longer exists in torch 2.14. |
| No dropout | [preserved] | The released `--dropout` argument and `nn.Dropout` are never applied. |
| Released lossy resume not reproduced | decision (4A-1) | Interrupted runs restart from scratch; completed runs are skipped. The released resume reset `History` and `global_step`. |
| Evaluation under `no_grad`, `.to(device)`, `weights_only` checkpoint loading | [impl] | Identical outputs. |
| Confusion matrix with explicit labels 1..K; an absent class raises | decision (4A-3) | Identical to the released metrics whenever all classes are present, which holds for all fixed test sets. |
| CCA Q/K/V gradients are zero on the first batch | [preserved] | `gamma` is initialised to 0 (released), so the attention branch only receives gradient after the first optimizer step. |
| Timings | decision (4A-4) | Informational only; the hardware differs from the paper's. |

## Data and protocol (Phase 3; spec `docs/PHASE3A_DATASET_SPEC.md`, audit Sec. E, H.1–H.3)

Verified by `tests/test_datasets.py`, `tests/test_augmentation.py` and `scripts/inspect_datasets.py`.

| Item | Label | Detail |
|---|---|---|
| `minmax_normalize`, `addZeroPadding`, patch window, `createPosWithoutZero` order | [preserved] | Equal (`np.array_equal`) to the original functions compiled from `data_loader.py`: full cubes for Trento and Augsburg, all labelled patches through `createImgCubeGenerator`. |
| Normalisation evaluated in row chunks | [impl] | Same global `amin`/`amax` scalars and element-wise operations, so bit-identical. Tested on float32, uint16 and float64 inputs; Berlin spot-checked against the formula. Avoids a second 1.6 GB copy for Berlin. |
| Trento input files | [protocol] | `Italy_hsi`, `Italy_lidar[..., 0]` and `allgrd`, used in place of the authors' Baidu `HSI.mat`/`LiDAR.mat`/`gt.mat`, which are not available. The fixed split is recovered from the MFT patch files (audit H.1). |
| Augsburg/Berlin input files | [protocol] | Hong et al. `data_HS_LR`/`data_SAR_HR`/`TrainImage`/`TestImage`. The released code has no pipeline for these datasets. Band counts match `main_test.py` (180/4, 244/4). |
| Fixed split instead of augment-then-random-split (D2) | [protocol] | Headline protocol, per the paper's Tables 1, 2 and 4. |
| Pixel-level validation split before augmentation | [protocol] | **The validation set keeps the released code's behaviour of containing three augmented variants per validation pixel. Unlike the released code (defect D4), the split is made at pixel level before augmentation, so no original pixel contributes samples to both training and validation.** |
| Test pixels never augmented; evaluation on test pixels only (D3) | [protocol] | Headline. `mainqmf`'s all-labelled-pixel evaluation exists only in the Trento diagnostic. |
| Augmentation randomness | [inference] | **The released `data_loader.py` never seeds `np.random` and runs as a separate, cache-once script, so the authors' augmentation draws came from OS entropy and cannot be recovered. `aug_seed = 430` gives a deterministic reconstruction of the released cache-once workflow: one augmentation realisation shared by all ten runs, with runs differing only in training seed (430–439). Our runs are exactly reproducible; agreement with the paper can only be statistical. Sharing one realisation across runs is an inference from the released workflow, since the paper does not say how its 10 runs were produced.** |
| Augmentation streams | [inference] | Clean training subset: `RandomState(430)`. Validation subset: `RandomState([430, 1])`. Diagnostic: `RandomState(430)` over all labelled pixels. Each stream walks its pixels in row-major order using the original call order. Lazy regeneration from per-pixel RNG-state snapshots is bit-identical to a sequential pass and to the original `data_aug_single_batch` (checks A–E). |
| Sample order inside the train/val datasets | [inference] | Pixel-major `[p0v0, p0v1, p0v2, p1v0, …]` with pixels in row-major order, which is the layout of `data_aug_single_batch`'s output. Order only affects which samples the training data loader's shuffle draws. |
| Trento released-code diagnostic | [protocol] | Audit H.2 R1–R10: augment all labelled pixels, then the de-shadowed first `splitTrainTestSet`, then the stratified 20% validation split. Leakage is reproduced on purpose: training and validation use 2,356 distinct pixels, 2,348 of which also appear in the released test set, and 2,239 of those are fixed Table 4 test pixels. Never a headline result. |
| Global min-max uses whole-scene covariates | [preserved] | Transductive, no labels (audit H.3). Recorded per run: where the min/max come from, and the number of fixed-split test pixels inside the 11×11 window of at least one fixed-split training pixel (13.50% / 14.05% / 2.32%). |

## Experimental campaign findings (Phase 4C; `docs/PHASE4C_PILOT_REPORT.md`, `results/trento_campaign_report.md`)

| Item | Label | Detail |
|---|---|---|
| Validation saturation freezes the released checkpoint selection (clean split) | [preserved]; **newly discovered** | **Trento clean, all 10 runs:** fused validation accuracy reaches 100% at epochs 5–8. Under the released strict-`>` rule no later epoch can improve, so the evaluated checkpoint is that early epoch and early stopping fires exactly 20 epochs later (epochs 25–28) while training loss is still falling. This is exactly the released behaviour, reproduced bit-for-bit. Paper Algorithm 1 instead states 500 epochs with no early stopping or selection. A secondary 500-epoch, final-epoch analysis (Group B) was approved as a post-pilot decision (`docs/PHASE4C_EXECUTION_PLAN.md` §13). For Trento it is **implemented, tested, committed and executed** (§13.9, §15; see the next two rows). |
| Group B: 500 epochs, no early stopping, no LR scheduler, final-epoch model (Trento) | [protocol] (secondary, post-pilot) | `configs/secondary/trento_500ep.yaml`. Deviates from the released code in three settings and in nothing else: (1) early stopping disabled, so exactly 500 epochs (paper Algorithm 1); (2) `ReduceLROnPlateau` removed, giving a constant LR of 1e-4. This equals the effective LR of every released run, where the scheduler is inert (audit H.6). Without early stopping it would no longer be inert, and would decay the LR about 15,000-fold after validation saturates (plan §13.3). (3) The final-epoch `checkpoint.pt` is evaluated; `model_best.pt` is not written. Validation is still computed and logged every epoch but drives no decision. The defaults are unchanged, so Group A's code path, config hashes and regenerated reports are identical (tested). Group B outputs live in a separate tree, and it is never used to select, replace or adjust Group A. **Executed for Trento (2026-12-01):** all 10 seeds completed exactly 500 epochs at a constant LR of 1e-4, with no scheduler or early stopping, and the final-epoch checkpoint evaluated. Independent validation passed 64/64 checks. Augsburg/Berlin Group B configs do not exist yet. |
| Trento Group B results vs. paper Table 8 and Group A | result (secondary) | Group B: OA 97.94 ± 0.21, AA 96.70 ± 0.43, Kappa (×100) 97.25 ± 0.28 (Δ vs. paper −1.82 / −2.88 / −2.44; Δ vs. Group A clean +0.89 / +0.82 / +1.17; OA higher on 9 of 10 seeds). Group B **improves on Group A clean but remains below the paper**. Roads (86.52 ± 2.52%, paper 99.18%) remains the weakest clean-split class. Training length and evaluated checkpoint (epoch 500 vs. epochs 5–8) changed **together**, so their individual effects **cannot be separated**. The Group A diagnostic (99.56 ± 0.15 OA) is still closest to the paper. It differs from the clean groups in more than leakage (overlapping and larger training-pixel set, 29–48 epochs), so it **does not prove that data leakage alone explains the paper's result**. Details: `results/secondary_500ep/trento_group_b_report.md`. |
| Diagnostic validation does not saturate | **newly discovered** (measured) | **Trento released protocol:** maximum fused validation accuracy is 99.59–99.80% (never 100%), so best epochs are 9–28 and runs last 29–48 epochs. The diagnostic−clean difference therefore confounds leakage with a longer effective training length; these runs do not separate the two. |
| Group C: released augment-before-split pipeline + Group B training (Trento) | [protocol] (secondary, post-Group-B); **implemented and tested, not yet run** | `configs/secondary/trento_diagnostic_500ep.yaml`, run only through the standalone `group_c.py`. The data pipeline is the Group A diagnostic's, unchanged and verified identical (`tests/test_group_c.py`): 1,965 training and 492 validation augmented samples from 1,894 + 486 distinct pixels, of which 2,239 are fixed Table-4 test pixels. Training is Group B's: exactly 500 epochs, constant LR 1e-4, no scheduler, no early stopping, final-epoch checkpoint. The evaluated population is the same 29,395 fixed test pixels as Groups A and B, plus all 30,214 labelled pixels as `mainqmf` scores them. Purpose: hold training length and checkpoint selection constant between B and C, removing the confound in the row above. The B−C difference still combines leakage with a different, larger distinct-pixel training set (2,356 vs. 819), so it cannot attribute the paper's scores to leakage alone. Strictly additive: separate config, entry point, manifest, output tree and results, and no existing file changed. Plan §16. |
| Trento Group A results vs. paper Table 8 | result | Clean: OA 97.06 ± 1.18, AA 95.89 ± 1.07, Kappa 96.07 ± 1.56 (Δ −2.70 / −3.69 / −3.62). Diagnostic (leakage-affected): 99.56 ± 0.15 / 99.30 ± 0.25 / 99.41 ± 0.20 (Δ −0.20 / −0.28 / −0.28). Details in `results/trento_campaign_report.md`. |
| Post-run validation failure removes completion status | [impl] (campaign tool) | `scripts/run_campaign.py`: a run that fails its post-run checks is renamed to `seed_<n>.invalid-<k>` (all files kept) so it is never treated as complete. No run has triggered it. |
