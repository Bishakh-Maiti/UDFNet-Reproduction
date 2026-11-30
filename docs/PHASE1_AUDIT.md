# UDFNet Reproduction: Phase 1 Audit and Implementation Specification

## Context

**Goal.** Faithfully reproduce UDFNet (Wang et al., *Information Fusion* 123, 2025, 103249) on Trento, Augsburg and Berlin from one unified codebase in `UDFNet-Reproduction/`. The original repo `../UDFNet-Original/` stays read-only.

**Sources audited.**
- The full paper (`docs/UDFNet_Paper.pdf`): 17 pages, including the equations, Figs. 1–3 and Tables 1–14.
- Every file of the original repo: `models/ClassifierNet.py`, `main.py`, `main_test.py`, `data_loader.py`, `args_parser.py`, `utils/{crl_utils,utils,logger}.py`, `requirements.txt` and `readme.md`.
- The AsyFFNet baseline repo ([formango/HSI_SAR_Multisource_Classification_AsyFFNet](https://github.com/formango/HSI_SAR_Multisource_Classification_AsyFFNet)). The paper says FEP is "directly constructed" on AsyFFNet.
- The local dataset files.

The original model was instantiated in the `udfnet` conda env (torch 2.14.1+cu130, RTX 4060) through read-only scratchpad scripts, with no bytecode written into the original repo.

### Decisions you made (2026-11-30)

| Decision | Choice |
|---|---|
| Canonical architecture | **Released code.** It reproduces Table 9 parameters and FLOPs. Paper-text-only CCA and α/β features are documented, not implemented. |
| Headline protocol | **Fixed standard split** (Tables 1/2/4), plus a Trento-only **released-code-protocol diagnostic**. |
| BN L1 sparsity (λ = 0.05) | **OFF by default**, matching the released UDFNet code. A config switch allows ON. |
| Schedule | **Paper values where stated, code mechanics where the paper is silent.** 10 runs, seeds 430–439. |

---

## A. Paper analysis

### A.1 Architecture as described (Sec. 3, Fig. 1)

The pipeline is: inputs → FEP → CCA → per-modality classifier → energy-based dynamic fusion.

- **Inputs.** `x_HSI ∈ R^{L×S×S}` and `x_Rad ∈ R^{B×S×S}`, where S×S is the patch.
- **FEP (Eq. 8)** is built on AsyFFNet [36]:
  - An initial conv per modality for dimension alignment, with no weight sharing.
  - Two residual blocks with shared weights but per-modality BN.
  - Asymmetric propagation: when a channel's BN scale factor is below a threshold, that channel is replaced by the other modality's channel.
- **Improved CCA (Eqs. 9–15, Fig. 2):**
  - 1×1 convolutions produce Q and K (C′ channels) and V (C channels).
  - Text only: multi-head split (h heads), learnable positional encodings P_Q, P_K ∈ R^{C′/h×S×S}, and softmax scaled by √d_k with d_k = hC′.
  - Each position attends over the 2S−1 positions in its row and column.
  - Output: `z′ = LayerNorm(z + η·O)`.
  - **Fig. 2 shows only a single-head CCA with a plain residual.**
- **UDF (Eqs. 2, 16, 17):**
  - Fusion: `f(x) = Σ_m λ_m g_m(x_m)`.
  - Fusion weights: `λ_m = α_m u_m + β_m`, with learnable α_m < 0 and β_m ≥ 0.
  - Energy: `u_m = −τ_m log Σ_k exp(g_m^k / τ_m)`.
- **Regularisation (Eqs. 18–20):** a ranking hinge between fusion weights and historical average training losses.
- **Loss (Eq. 21):** `L = CE(y, f(x)) + Σ_m CE(y, g_m(x_m)) + γ·L_extra`.

### A.2 Training (Algorithm 1, Sec. 4.2)

- Settings: batch 64, Adam, lr 1e-4, weight decay 1e-5, max 500 epochs, seed 430.
- 20% of the training set is held out as validation.
- "Regularization Factor used for sparse constraint λ = 0.05"; number of residual blocks n = 2.
- Results are averaged over 10 independent runs; the † marks use 95% confidence intervals.
- Hardware and software: RTX 3060 Ti, PyTorch 2.0.0, Python 3.8.
- **Not stated in the paper:** patch size, hidden width, heads, C′, τ, γ, seeds of the 10 runs, augmentation, normalisation, LR schedule, early stopping.

### A.3 Datasets (Tables 1–4)

The split is "as specified in [26,36]; test division fixed".

| Dataset | Modalities | Classes | Train | Test |
|---|---|---|---|---|
| Trento | HSI 63 + LiDAR | 6 | 819 (129/125/105/154/184/122) | 29,395 (3905/2778/374/8969/10317/3052) |
| Augsburg | HSI 180 + SAR 4 | 7 | 761 (146/264/21/248/52/7/23) | 77,533 (13361/30065/3830/26609/523/1638/1507) |
| Berlin | HSI 244 + SAR 4 | 8 | 2,820 (443/423/499/376/331/280/298/170) | 461,851 (54511/268219/19067/58906/17095/13025/24526/6502) |

### A.4 Published UDFNet results: the primary reference (Tables 5, 6, 8; mean ± std over 10 runs; Kappa ×100)

Only these main benchmark tables are reproduction targets (§H.4). Text values and Tables 13–14 are recorded separately as inconsistencies (§A.5) and never used as targets.

| Dataset | Per-class accuracy (%) | OA | AA | Kappa |
|---|---|---|---|---|
| Berlin | 93.12, 83.67, 91.43, 92.41, 97.54, 89.48, 71.31, 92.73 | 86.38±0.69 | 88.89±0.45 | 80.07±0.85 |
| Augsburg | 98.18, 97.55, 81.11, 98.22, 95.17, 15.38, 57.48 | 94.56±0.41 | 77.57±0.59 | 92.19±0.47 |
| Trento | 99.73, 99.02, 99.53, 100.00, 99.95, 99.18 | 99.76±0.09 | 99.58±0.15 | 99.69±0.11 |
| MUUFL (reference only, out of scope) | n/a | 95.08±0.15 | 84.83±0.51 | 93.48±0.17 |

Complexity (Table 9), in Params / "FLOPs":

| Dataset | Params | FLOPs |
|---|---|---|
| Berlin | 0.96M | 129.14M |
| Augsburg | 0.95M | 128.14M |
| MUUFL | 0.93M | 126.32M |
| Trento | 0.93M | 126.28M |

### A.5 Internal inconsistencies in the paper (to document, not "fix")

1. **Text vs. tables.**
   - Berlin: text gives 86.37 / 88.95 / 80.05; Table 5 gives 86.38 / 88.89 / 80.07.
   - Trento: text gives AA 99.57 and κ 99.68; the table gives 99.58 and 99.69. Buildings: text 99.01, table 99.02.
   - Augsburg Low Plants: text 98.26, table 98.22.
2. **Berlin class names.** The text maps class names to rows inconsistently with Table 1. "Allotment 71.31%" is row 7, but Table 1 has row 6 as Allotment.
3. **Ablation full-model rows (Tables 13/14) do not match Tables 6–8.**
   - Augsburg: 95.01 / 77.99 / 92.84.
   - MUUFL: 95.71 / 86.45 / 94.32.
   - Trento: 99.88 / 99.81 / 99.84.
   - Only Berlin matches.
4. **Table 12 duplication.** Table 12 (MUUFL) repeats several rows of Table 11 (Berlin) verbatim.
5. **Parameter claim.** Sec. 4.3.2 says UDFNet has about 10–12% more parameters than AsyFFNet, but Table 9 shows 0.93M < 1.07M.
6. **Fig. 1 vs. code sharing.** Fig. 1 draws separate CCA and Classifier boxes per branch, but the code shares their weights, and the parameter count confirms the sharing.
7. **Fig. 3** is a generic evidential (belief-mass) fusion illustration. It does not depict the energy-based scheme.

---

## B. Repository analysis

### B.1 Structure

```
UDFNet-Original/
  main.py           training loop, ranking loss, eval; hardcoded Trento model
  main_test.py      full-image inference + OA/AA/Kappa (mainqmf)
  data_loader.py    patch extraction, ×3 offline augmentation, split, cache to data/<ds>/modified/*.pt
  args_parser.py    dataset/patch/batch args
  models/ClassifierNet.py   whole model
  utils/crl_utils.py History (ranking-loss memory)
  utils/utils.py    seed, checkpoint
  utils/logger.py   logger
  data/link.txt     Baidu link only (no data); no checkpoints
```

### B.2 Forward pass (`Netqmf`, hidden = 128, patch 11)

1. **Stem.** `conv_00`: 1×1 conv L→128 + BN, then ReLU (HSI). `conv_11`: 1×1 conv B→128 + BN, then ReLU (radar). These are unshared.
2. **Shared 3×3 conv.** `conv1`: 3×3 conv, padding 0, 128→128, **shared**. Per-modality BN (`bn1`), then ReLU. Spatial size goes 11 → 9.
3. **`layer`: two shared Bottlenecks with per-modality BN.** Each block runs conv1×1 → BN → ReLU → conv3×3 → BN2 → **Exchange** → ReLU → conv1×1 → BN3, then the residual add and ReLU.
   - Exchange: channel c of modality i is taken from the other modality when |γ_bn2,i[c]| < 0.02.
   - **Quirk:** `_make_layer` passes `expansion=planes` to block 2, so its midplane is 128 // 128 = **1** (block 1 has midplane 64). AsyFFNet has the identical quirk.
4. **Dead code.** `ens = Σ softmax(alpha)_l · out[l].detach()` is appended to `out` but never used. `alpha` (2 parameters) gets no gradient.
5. **CCA.** `ccnet = CrissCrossAttention(128)`, **shared** across modalities.
   - Q and K are 1×1 convs 128→16 (with bias); V is a 1×1 conv 128→128.
   - Single head, no √d scaling, no positional encoding, no LayerNorm.
   - The diagonal is masked with −inf in the H branch, which gives 2S−1 positions.
   - Output: `γ·(out_H + out_W) + x`, with γ initialised to 0.
   - The class is defined twice, identically. `INF()` calls `.cuda()`.
6. **External attention** (`External_attention(128)`, shared):
   - conv1×1 (with bias), then Conv1d 128→32 and Conv1d 32→128 (no bias).
   - Softmax over N, then normalisation over k.
   - conv1×1 + BN, then residual add and ReLU.
7. **SCConv** (`SCConv(128, 128)`, shared): a self-calibrated convolution with four 3×3 conv+BN branches and two 1×1 conv+BN. It **concatenates to 256 channels**.
8. **Classifier** (shared): AdaptiveAvgPool → fc1 (256→128) → ReLU → fc2 (128→K). `nn.Dropout` is constructed but unused.
9. **Fusion.**
   - `energy_m = log(sum(exp(logits_m)))` (plain formula, not `logsumexp`).
   - `conf_m = energy_m / 10`.
   - `fused = hsi_logits·conf_hsi.detach() + sar_logits·conf_sar.detach()`.
   - The model returns `(fused, hsi_logits, sar_logits, conf_hsi, conf_sar)`; the conf values are **not** detached.

### B.3 Training (`main.py`)

- **Data.** Loads the cached `X_train_l.pt` and related files, then a stratified 20% validation split with `train_test_split(random_state=128)`.
- **Optimiser and schedule.**
  - Adam, lr 1e-4, wd 1e-5; batch 64 (hardcoded).
  - **Gradient accumulation 3:** the loss is divided by 3, and the optimizer steps every 3 batches on a global counter. `zero_grad` also runs at each epoch start, which discards partial accumulation.
  - `ReduceLROnPlateau(mode='max', patience=50, factor=0.3)` on validation fused accuracy.
  - Early stopping with patience 20; the best checkpoint is chosen by strictly-greater validation fused accuracy.
  - `max_epochs` defaults to 1000 and the seed to 1.
- **Loss** = CE(hsi) + CE(sar) + CE(fused) + lamb·(rank_hsi + rank_sar), with lamb = 1.
  - **Rank loss** (the CRL/QMF implementation): `History` accumulates each sample's per-epoch CE loss (it is named "correctness").
  - Pairs are formed by `torch.roll(·, −1)` within the batch. Targets and margins come from the min-max-normalised cumulative loss.
  - It uses `MarginRankingLoss(0)(conf, roll(conf) + margin/target, −target)`.
  - `max_correctness_update` is never called.
- **No L1 sparsity term.** AsyFFNet's `0.05·Σ|bn2 weight half-slices|` is absent.

### B.4 Evaluation (`main_test.mainqmf`)

- Min-max normalisation and zero padding, then inference in batches of 200 over **every labelled pixel of `gt.mat`**, training pixels included.
- OA is computed with `accuracy_score`; AA is the mean of per-class recall (`diag(cm)/cm.sum(1)`); Kappa uses `cohen_kappa_score`.
- Hardcoded `LiDAR.mat` key and `reshape(166, 600, 1)` mean this path works for **Trento only**.

### B.5 Data pipeline (`data_loader.build_datasets`, Trento only)

1. **Normalisation.** Global min-max per modality, over all bands jointly and the whole image.
2. **Patches.** Zero padding with an 11×11 window, built for all labelled pixels.
3. **Offline ×3 augmentation** of every labelled pixel:
   - the original patch;
   - `flip(patch + N(0, 0.02), axis=1)`, with noise drawn independently per modality;
   - `rot90(k)` with one random k shared by both modalities.
   - The augmentation is **not seeded**.
4. **Per-class random selection** of Table-4 test count × 3 *augmented samples* as "test"; the rest, about 3 × 819, becomes "train".

### B.6 Repository defects found

| # | Defect | Effect |
|---|---|---|
| D1 | `splitTrainTestSet` is defined twice; the second (ratio-based) shadows the first (per-class counts). | `build_datasets` crashes (`test_size=dict`). The published cache-generation script cannot run as-is. |
| D2 | Augment-then-split. | Augmented copies of the same pixel land in train and test. **Train/test leakage.** |
| D3 | `mainqmf` scores all labelled pixels. | Reported metrics include training pixels. |
| D4 | Validation is split from augmented samples. | Train→validation leakage through copies. |
| D5 | Trento hardcoded in `main.py` (63/1/6), `data_loader` (166×600, Trento test counts) and `main_test` (`LiDAR.mat`). | No working Augsburg or Berlin path. Berlin would need about 165 GB of cached patches. |
| D6 | `args_parser.parse_args()` runs at import while `main.py` asserts there are no unknown args. | No CLI arguments are usable; defaults only. |
| D7 | `INF()` and `History` call `.cuda()`. | GPU only. |
| D8 | Unseeded `np.random` in augmentation. | Non-reproducible data. |
| D9 | `seed=1` and `max_epochs=1000` defaults. | These contradict the paper (430 and 500). |
| D10 | `ReduceLROnPlateau(..., verbose=True)`. | `TypeError` on the local torch 2.14.1, because the `verbose` argument has been removed. Another reason the repo cannot run unchanged locally. |
| D11 | Scheduler patience 50 > early-stopping patience 20, on the same metric. | The scheduler can **never** reduce the LR (§H.6), so the LR is effectively constant at 1e-4. |

---

## C. Paper vs. code comparison

| Component | Paper | Original code | Status | Action |
|---|---|---|---|---|
| Stem conv | Unshared conv for alignment | Unshared 1×1+BN per modality, then **shared** 3×3 conv (padding 0) + per-modality BN | Code more specific | Follow code |
| Residual blocks | 2, shared weights, per-modality BN | 2 Bottlenecks; block 2 midplane = 1 (quirk) | Match (with quirk) | Follow code; document quirk |
| Channel exchange | BN scale < threshold → swap | `Exchange` on bn2, threshold 0.02 | Match | Follow code |
| L1 sparsity λ = 0.05 | Stated | Absent (present in AsyFFNet) | **Mismatch** | Default OFF (your decision); `l1_sparsity` switch implemented exactly as in AsyFFNet |
| CCA structure | Multi-head + PE + √d_k + LayerNorm(z + ηO) | Single head, no PE/scale/LayerNorm, γ·O + z, γ₀ = 0, C′ = C/8 | **Mismatch** (Fig. 2 matches code) | Follow code; document |
| CCA sharing | Fig. 1 shows two boxes | One shared module | Mismatch with figure | Follow code (parameter count confirms sharing) |
| External attention + SCConv | **Not mentioned** | Present, shared, 665K parameters (71%) | **Omitted by paper** | Keep (inherited from AsyFFNet; required for 0.93M) |
| Classifier | Per-modality box | Shared GAP → FC 256→128 → ReLU → FC→K | Mismatch with figure | Follow code |
| Energy u_m | −τ log Σ exp(g/τ) | log Σ exp(g), τ = 1 (sign flipped) | Consistent with τ = 1 | Follow code (exact formula) |
| Fusion weight λ_m | α_m u_m + β_m, learnable | Fixed: λ = −u/10 (α = −0.1, β = 0), detached | **Mismatch** | Follow code; document |
| Regulariser | Eqs. 18–20 (windowed mean loss) | CRL ranking: cumulative loss + MarginRankingLoss | Partial | Follow code |
| γ (regulariser weight) | Unspecified | `lamb = 1` | Code fills a gap | Use 1 |
| Hidden width, patch size | Unspecified | 128; 11 (FLOPs confirm 11 for all four datasets) | Code fills a gap | 128 / 11 |
| Optimiser, lr, wd, batch | Adam, 1e-4, 1e-5, 64 | Same, + gradient accumulation ×3 | Match + extra | Follow both |
| Epochs / seed | 500 / 430 | 1000 + early stop 20 / 1 | Mismatch | 500 max + early stop 20; seeds 430–439 |
| LR schedule | Unspecified | ReduceLROnPlateau(max, 50, 0.3); provably never fires before early stopping (patience 20) | Code fills a gap; inert in practice | Preserve exactly; document that the LR stays constant (§H.6) |
| Augmentation | Not mentioned | ×3 offline (noise+flip, rot90) | Code only | Use (training data only) |
| Normalisation | Not mentioned | Global min-max per modality | Code only | Use |
| Split | Fixed, Tables 1–4 | Random augment-then-split (Trento) | **Mismatch** | Fixed split (headline) + Trento diagnostic |
| Evaluation pixels | Test set | All labelled pixels | **Mismatch** | Test pixels only (headline) |
| Metrics | OA, AA, Kappa | Same (AA = mean per-class recall) | Match | Same + confusion matrix |
| Runs | 10, mean ± std | Single run | Gap | 10 runs |

---

## D. Architecture verification (measured on the original `Netqmf`)

| Dataset (bands, radar, classes) | Total = trainable params | Paper | BN buffers (not counted) |
|---|---|---|---|
| Trento (63, 1, 6) | **931,514** | 0.93M ✓ | 4,383 |
| MUUFL (64, 2, 11) | 932,415 | 0.93M ✓ | 4,383 |
| Augsburg (180, 4, 7) | **947,003** | 0.95M ✓ | 4,383 |
| Berlin (244, 4, 8) | **955,324** | 0.96M ✓ | 4,383 |

**Module breakdown (Trento):**

| Module | Params |
|---|---|
| `conv_00` | 8,320 |
| `conv_11` | 384 |
| `conv1` | 147,456 |
| `bn1` | 512 |
| `layer` | 55,057 (block 1: 54,272; block 2: 785) |
| `ccnet` | 20,641 |
| `Attention` | 41,344 |
| `SCConv` | 624,128 |
| `classifier` | 33,670 |
| `alpha` | 2 |

- **Dataset dependence.** Only `conv_00` (128·L + 256), `conv_11` (128·B + 256) and `classifier.fc2` (129·K) vary between datasets. Every other module is the same.
- **Evidence that the paper's model is the code's model.**
  - Without SCConv and External attention the model would have about 266K parameters, which is far from 0.93M.
  - The paper-text CCA additions (PE, LayerNorm) would add only about 0.3–3K parameters, which Table 9's two-decimal precision cannot resolve.
- **FLOPs.** With `torch.utils.flop_counter`, patch 11, batch 1, the MACs are Trento 125.68M, MUUFL 125.71M, Augsburg 127.54M and Berlin 128.53M.
  - Paper: 126.28 / 126.32 / 128.14 / 129.14M.
  - There is a constant +0.60M offset (consistent with a counter that also counts BN and element-wise ops, e.g. thop).
  - The between-dataset differences match exactly.
  - So the paper's "FLOPs" are MACs, measured at **patch 11 for every dataset**, on the code architecture.
  - The nearest alternatives are far off: patch 9 gives about 76M and patch 13 about 188M.
- **Weight sharing.** CCA, External attention, SCConv, Classifier, `conv1` and the Bottleneck convs are shared. Per-modality components are `conv_00`/`conv_11` and every BN (via `BatchNorm2dParallel`). No duplicated or missing parameters remain once the dead `alpha` is accounted for.

---

## E. Dataset implementation plan (local files verified)

| | Trento | Augsburg | Berlin |
|---|---|---|---|
| Source | Full image: `Desktop/UDFNet-data/Trento/` (`Italy_hsi.mat` 166×600×63, `Italy_lidar.mat` 166×600×**2**, `allgrd.mat` with 30,214 labels). Fixed split: `Downloads/udfnet/udfnet/data/Trento/` (MFT `TrLabel` 819, `TeLabel` 29,395, `HSI_Tr`/`LIDAR_Tr` 11×11 patches, **no coordinates**) | `Downloads/udfnet/udfnet/data/augsburg/` (`data_HS_LR` 332×485×180 uint16, `data_SAR_HR` ×4 float64, `TrainImage` 761, `TestImage` 77,533, float32) | `Downloads/udfnet/udfnet/data/berlin/` (`data_HS_LR` 1723×476×244 float64 with min −0.027, `data_SAR_HR` ×4, `TrainImage` 2,820, `TestImage` 461,851) |
| Counts vs. paper | Exact match to Table 4 | Exact match to Table 2 | Exact match to Table 1 |
| `data_DSM` | n/a | Not used (the paper uses HSI+SAR) | n/a |
| Dataset-specific work | **Already verified (read-only, §H.1):** fixed-split coordinates recovered for all 30,214 pixels, and LiDAR = **channel 0**. Phase 3 re-runs the same procedure inside the codebase as a tested, cached step. | Cast labels to int (`TestImage` is float32) | Lazy patches (test patches alone would be about 54 GB). Inference over 461,851 pixels. |

**Shared preprocessing (code-faithful).**
- Global min-max per modality, ×3 offline augmentation as in `data_aug_single_batch`, zero padding with an 11×11 window, labels 1..K → 0..K−1.

**Deviations from the released code, required by the chosen protocol (documented):**
- The split happens at **pixel level before augmentation**.
- Validation is a stratified 20% of training pixels (`random_state=128`), then augmented ×3 like training (mirroring the code's augmented validation set).
- Augmentation randomness is seeded per run.
- No test **label** or test-pixel identity is used by training, validation or preprocessing. Global min-max does use whole-image covariates, including the test region: that is transductive preprocessing, not label leakage, and is documented per §H.3.

**Trento released-code-protocol diagnostic.**
- This reproduces the *intended* released-code protocol, not the repo run unchanged (which crashes). The exact reconstructed and verbatim operations are listed in §H.2.
- Evaluation is reported on (a) all labelled pixels, as `mainqmf` does, and (b) the fixed test pixels.
- This quantifies leakage. It is never used as the headline.

**Validation checks (`datasets/validation.py`, run at every load):**
- Shapes and band counts.
- Finite values.
- Integer labels in 1..K; per-class counts equal the paper tables.
- Train ∩ test = ∅, and validation ⊂ train.
- HSI, radar and label grids have identical H×W (co-registration).
- Post-normalisation range is [0, 1].
- Patch centre equals the source pixel.
- A SHA-256 of the test mask is saved with every result.

---

## F. Unresolved questions

**Critical (resolved by your decisions above):** architecture source, split protocol, L1 sparsity, schedule.

**Non-critical ambiguities (inference documented in `docs/DEVIATIONS.md`):**
1. Seeds for the 10 runs: 430–439 (the paper gives only 430).
2. Std convention: report ddof = 1, and also store ddof = 0.
3. Validation augmentation: ×3, as in the code.
4. ~~Trento LiDAR channel~~ → **now confirmed: channel 0** (§H.1).
5. ~~Trento split coordinates~~ → **now confirmed: recovered exactly** (§H.1). Remaining caveat: the authors' Baidu `LiDAR.mat` and `gt.mat` could not be compared byte-for-byte, because they aren't available locally.
6. Exact numerics of `log(sum(exp))` vs. `logsumexp`: keep the code's formula, and add a test guarding against overflow.
7. Augsburg SAR channels 3–4 become very small after global min-max, below the noise σ. This is inherited and not changed.
8. Framework drift: torch 2.0/2.1 vs. local 2.14. This is documented, and bit-identical results are not expected.

**Confirmed implementation details:**
- Adam with lr 1e-4 and wd 1e-5; batch 64.
- Hidden 128; 2 residual blocks; `bn_threshold` 0.02.
- Patch 11 (FLOP evidence).
- The energy fusion formula.
- Three CE heads plus the rank loss (weight 1).
- 20% validation split.
- OA / AA (mean per-class recall) / Kappa.
- Parameter counts.

---

## H. Clarifications (review round 1, 2026-11-30)

### H.1 Trento LiDAR channel: verified evidence

**Correction to my earlier wording.** The first version of §F said "resolved empirically", but at that point the channel had **not** been determined; it was a planned Phase 3 step. It has now been verified, read-only, with scratchpad scripts `trento_match.py` and `trento_ties.py`. No project files were touched.

**Channel index: `Italy_lidar.mat['data'][..., 0]`** (0-based), out of shape 166×600×2.

| | ch0 | ch1 |
|---|---|---|
| Range / distinct values | 0–20.15 / 68,965 (continuous elevation-like) | 0–2,901 / 204 (discrete) |
| Correlation with the other channel | −0.27 | −0.27 |
| Train: full 11×11 patches exactly matching MFT `LIDAR_Tr` (max abs err < 1e-6) | **819 / 819** (max err 3.0e-8) | 0 / 819 (median err 0.14) |
| Test: full 11×11 patches exactly matching MFT `LIDAR_Te` | **29,395 / 29,395** after tie resolution | 0 / 29,395 |

**Procedure.**
1. Normalise the full image the way MFT stored its patches.
   - HSI: **per-band** min-max reproduces MFT (max centre distance 2.1e-7, labels agree 100%); global min-max does not (distance up to 1.92, labels agree 48%).
   - LiDAR: global min-max per channel.
2. For every MFT patch, find labelled pixels whose centre spectrum is within 1e-6, using GPU nearest-neighbour search.
3. Accept a coordinate only if its `allgrd` label equals the MFT label **and** the full zero-padded 11×11 HSI patch and LiDAR patch both match within 1e-6.
   - 31 test samples have more than one pixel with an identical centre spectrum. Each one resolves to **exactly one** full-patch match.
   - 0 samples are unresolved.
4. Check the recovered sets:
   - train 819 and test 29,395 coordinates, all unique;
   - train ∩ test = ∅;
   - train ∪ test = all 30,214 labelled pixels of `allgrd`;
   - per-class counts equal Table 4 exactly (129/125/105/154/184/122 and 3905/2778/374/8969/10317/3052).

**Cross-checks.**
- The model needs radar = 1 channel; `conv_11` has 384 parameters, which is part of the 931,514 count.
- The earlier converted `LiDAR.mat` in the user's other workspace equals ch0 exactly.

**Limits of the evidence.**
- This proves ch0 is the LiDAR used by MFT [26], whose split the paper cites. It cannot prove byte-identity with the authors' Baidu `LiDAR.mat`, which isn't available.
- MFT's per-band HSI normalisation was used **only for matching coordinates**. Model inputs use the released code's global min-max on raw data.

**In the codebase.** `datasets/trento_split.py` repeats this procedure, writes `data_cache/trento_split.npz` (coordinates, LiDAR channel, SHA-256 of the inputs), and fails loudly if any check fails. A test asserts all of the checks above.

### H.2 Released-code diagnostic: "intended protocol" vs. "original repo unchanged"

**Running the original repository unchanged is not possible, and will not be attempted.**
- `data_loader.py` binds `splitTrainTestSet` twice (lines 49 and 236). The module keeps the line-236 ratio version.
- `build_datasets` calls it with a dict of per-class counts. sklearn rejects that: *"InvalidParameterError: The 'test_size' parameter of train_test_split must be a float…"* (checked in isolation with sklearn 1.9.1; the pinned 1.3.2 also validates parameters).
- `main.py` can only consume `.pt` caches that this function was meant to produce. Its argparse conflict (D6) also blocks every non-default setting.
- The only original code that gets executed is the read-only import of `models/ClassifierNet.py` and `utils/crl_utils.py` in equivalence tests.

**The diagnostic reproduces the *intended* released-code protocol.** Each operation is labelled *reconstructed* (we had to decide something) or *verbatim* (identical semantics to the released code):

| # | Operation | Status | Exact rule |
|---|---|---|---|
| R1 | Input files `HSI.mat` / `LiDAR.mat` / `gt.mat` | Reconstructed | `Italy_hsi`, `Italy_lidar[...,0]` and `allgrd` (Baidu originals unavailable) |
| R2 | Global min-max per modality; patch order = row-major scan of `gt > 0` (`createPosWithoutZero`) | Verbatim | n/a |
| R3 | ×3 augmentation per pixel: [orig, flip(·+N(0,.02), axis=1), rot90(k)], interleaved in that order | Verbatim semantics | n/a |
| R4 | Augmentation RNG | Reconstructed | The original is unseeded. We seed `np.random` per run and keep the original call order: normal(hsi), normal(sar), randint(4) per pixel. |
| R5 | Train/test split = the **first** (shadowed) `splitTrainTestSet` | Reconstructed (de-shadowed) | Per class in key order 1..6: `sklearn.utils.shuffle(indices, random_state=128)`, test = first `count×3`. Then concatenate and do a final `shuffle(X, gt, random_state=128)`. |
| R6 | Offline `.pt` cache | Reconstructed | Replaced by lazy, index-identical generation (same samples, no cache) |
| R7 | Validation split = the second `splitTrainTestSet` (ratio 0.2, `random_state=128`, stratified) on the augmented train set | Verbatim | n/a |
| R8 | Evaluation = `mainqmf`: every labelled pixel, batch 200 | Verbatim semantics | Dataset-agnostic loading, no hardcoded reshape. **Also** reported on the fixed test pixels. |
| R9 | Model, loss, rank loss, optimiser, accumulation, scheduler, early stopping | Verbatim | Same modules as the headline |
| R10 | Seeds and max epochs | Reconstructed | Same as headline (430–439, 500), so the diagnostic differs from the headline **only in protocol**. The released defaults (seed 1, 1000 epochs) are documented. |

The diagnostic's outputs are tagged `protocol: released_code_intended` and are never compared against the paper as reproduction results.

### H.3 Global min-max: transductive covariates, not label leakage

| | Uses test-pixel **covariates** (spectra / elevation) | Uses test **labels** or selects on test data |
|---|---|---|
| Global min-max over the whole image (2 scalars per modality) | **Yes**, unsupervised and transductive | No |
| 11×11 patches of training pixels containing neighbouring test pixels | **Yes**, inherent to patch-based HSI classification | No |
| Released-code augment-then-split (D2) / scoring training pixels (D3) | n/a | **Yes**: this is label leakage, excluded from the headline |

**Decision.** Keep the released code's global min-max for fidelity. This is a transductive preprocessing choice, not label leakage: the min/max scalars depend on the whole scene's covariates, but no label, test-pixel identity or test outcome is used.

**How it is documented:**
1. `docs/PREPROCESSING_NOTES.md` carries this statement and the table.
2. Every `metrics.json` gets a `preprocessing` block:
   - `normalization: global_minmax_full_image`, `uses_test_covariates: true`, `uses_test_labels: false`;
   - the per-modality min/max values;
   - the label status (train / test / unlabelled) of the pixel holding each min and max;
   - the number of test pixels that fall inside at least one training patch window.
3. The final report states it under "Protocol notes".

No train-only-statistics variant is run (that would be an addition), but the recorded values allow one later if you want it.

### H.4 Published reference values

- `published_results.yaml` holds **only** the UDFNet columns of Tables 5, 6 and 8: per-class, OA, AA and Kappa, each mean ± std. It also holds Table 9 complexity.
- All comparisons and differences use these numbers.
- Text values, Tables 13–14, Table 12 duplication, the AsyFFNet parameter claim and the Berlin class-name mismatch go only into `docs/PAPER_INCONSISTENCIES.md`.

### H.5 Phase 2 scope confirmation

**Phase 2 reproduces the released `Netqmf` architecture exactly.**
- No added, removed or resized modules.
- Same attribute names, so `state_dict` keys are interchangeable.
- Same weight sharing.
- Same quirks: the block-2 midplane of 1, the unused `alpha` and its `ens` computation, γ initialised to 0, `log(sum(exp))`, and the constructed-but-unused `nn.Dropout` in the Classifier.

**Implementation-level changes only, all numerically identical:**
- `INF` uses the input's device instead of `.cuda()`.
- The duplicate `CrissCrossAttention` class becomes a single copy.
- Classes that `Netqmf` never instantiates are not ported: the custom `Dropout`, `LayerNorm` and `conv3x3`.

The L1 switch belongs to the training loss, not the architecture, and is OFF by default.

**Exact counts asserted by tests (`tests/test_param_count.py` and `scripts/verify_parameters.py`):**

| Module | Trento (63/1/6) | Augsburg (180/4/7) | Berlin (244/4/8) |
|---|---|---|---|
| `conv_00` | 8,320 | 23,296 | 31,488 |
| `conv_11` | 384 | 768 | 768 |
| `conv1` | 147,456 | 147,456 | 147,456 |
| `bn1` | 512 | 512 | 512 |
| `layer` (block 1 / block 2) | 55,057 (54,272 / 785) | 55,057 | 55,057 |
| `ccnet` | 20,641 | 20,641 | 20,641 |
| `Attention` | 41,344 | 41,344 | 41,344 |
| `SCConv` | 624,128 | 624,128 | 624,128 |
| `classifier` | 33,670 | 33,799 | 33,928 |
| `alpha` | 2 | 2 | 2 |
| **Total (= trainable)** | **931,514** | **947,003** | **955,324** |
| BN running buffers (reported, not counted) | 4,383 | 4,383 | 4,383 |

**Further assertions:**
- The `(name, shape)` list equals the original `Netqmf`'s `named_parameters()` for each config.
- trainable == total.
- No tensor is registered twice (unique storage count = parameter count).
- Closed-form check: dataset-dependent params = 128·L + 256 + 128·B + 256 + 129·K.
- Forward-pass equivalence with the original under transplanted weights.
- MACs at patch 11 equal the original's.

### H.6 LR scheduler vs. early stopping (review round 2)

**What the original loop does each epoch** (`main.py` lines 271–298):
1. `tuning_metric = metrics["hsi_sar_acc"]`
2. `scheduler.step(tuning_metric)`
3. `is_improvement = tuning_metric > best_metric`
4. `n_no_improve` resets to 0 on an improvement, otherwise increments.
5. Save the checkpoint, with `model_best.pt` written on improvement.
6. `if n_no_improve >= 20: break`

**Q2: are both mechanisms monitoring the same metric?** Yes. Both use validation accuracy of the **fused** logits, read once per epoch from the same value. Validation includes the ×3 augmented copies. The two improvement tests differ:

| | Improvement test | Fires when |
|---|---|---|
| Early stopping | strict `m > best` | `n_no_improve >= 20` |
| Scheduler (torch defaults `threshold=1e-4`, `threshold_mode='rel'`, `cooldown=0`) | `m > best·(1 + 1e-4)` | `num_bad_epochs > 50`, i.e. 51 consecutive bad epochs |

**Q1: does the scheduler ever activate before early stopping? No, not in any configuration we will run.**

- **Proof.**
  - Validation accuracy takes values c/N. The smallest strict gain, from c/N to (c+1)/N, also passes the scheduler's relative threshold exactly when (c+1) > c·1.0001, i.e. when c < 10,000.
  - Every validation set here has N ≪ 10,000:

    | Validation set | Samples |
    |---|---|
    | Trento | ≈492 (164 pixels × 3) |
    | Augsburg | ≈459 |
    | Berlin | ≈1,692 |
    | Trento released-protocol diagnostic | ≈492 |

  - So both mechanisms see an improvement on exactly the same epochs, and their counters are always identical.
  - A reduction needs 51 consecutive bad epochs, but early stopping ends training at 20.
  - If training reaches the 500-epoch cap instead, the counter never exceeded 19 either.
- **Empirical check.** The real torch 2.14.1 `ReduceLROnPlateau` was driven through the replicated control flow (`sched_check.py`), with random validation-accuracy trajectories, 2,000 runs per validation size:
  - Zero LR reductions in all 12,000 runs.
  - Counters identical at every epoch whenever the best correct count was below 10,000.
  - Validation sizes tested: 459, 492, 1,692 and 9,999, plus hypothetical 20,000 and 60,000. Even in the hypothetical cases no reduction occurred.
- **Consequence.** The learning rate is **constant at 1e-4 for the whole of every run**. In the released code the scheduler is inert. This also squares with the paper, which mentions no LR schedule.

**Q3: preserve it exactly? Yes.** Neither patience value changes.
- The scheduler is constructed as `ReduceLROnPlateau(opt, mode="max", patience=50, factor=0.3)` with torch defaults (`verbose` dropped, because it no longer exists; it only printed messages). It is stepped every epoch with the fused validation accuracy, **before** the early-stopping check.
- The scheduler's state is saved in checkpoints.
- **Documentation and monitoring (no behaviour change):**
  - The per-epoch LR goes into the train log.
  - `metrics.json` records `lr_reductions` (expected 0), `final_lr`, `stop_reason` (`early_stop` / `max_epochs`) and `best_epoch`.
  - `docs/DEVIATIONS.md` and the final report state that the schedule is inert in the released configuration.
- **Test.** `tests/test_training.py` feeds a synthetic accuracy sequence through the trainer's epoch-end logic. It asserts that the counters are identical, that training stops after 20 non-improving epochs, and that the LR is unchanged.

---

## G. Implementation specification

```
UDFNet-Reproduction/
  configs/  trento.yaml  augsburg.yaml  berlin.yaml  trento_repo_protocol.yaml
  datasets/ base.py (PatchDataset: lazy padded-image patches, offline-seeded ×3 aug)
            preprocessing.py (minmax, pad, augment — ports of data_loader fns)
            trento.py augsburg.py berlin.py (loaders → full cubes + train/val/test coords)
            trento_split.py (MFT-patch → coordinate recovery, cached to data_cache/trento_split.npz + sha)
            repo_protocol.py (Trento diagnostic)  validation.py  dataset_registry.py
  models/   fep.py (ModuleParallel, BatchNorm2dParallel, Exchange, Bottleneck incl. midplane quirk, stem)
            criss_cross_attention.py (code CCA, device-agnostic INF)
            calibration.py (External_attention, SCConv — inherited from AsyFFNet)
            classification_head.py (shared Classifier)  fusion.py (energy conf, fused logits)
            udfnet.py (UDFNet == Netqmf; same param names/order)
  training/ losses.py (CE×3, History, rank_loss, optional AsyFFNet L1)  optimizer.py (Adam + plateau)
            trainer.py (accum×3 w/ global step & per-epoch zero_grad, early stop, best-val ckpt)
            evaluation.py (batched test-pixel inference, predictions.npz, class map .mat)
  utils/    metrics.py seed.py checkpoint.py parameter_count.py logging.py
  scripts/  verify_parameters.py  verify_against_original.py  aggregate_runs.py  compare_to_paper.py
  tests/    test_architecture.py test_param_count.py test_equivalence_original.py test_datasets.py
            test_training.py test_metrics.py test_reproducibility.py
  docs/     PHASE1_AUDIT.md (this audit) DEVIATIONS.md REPRODUCTION_LOG.md
            published_results.yaml (Tables 5/6/8 UDFNet column + Table 9 only)
            PAPER_INCONSISTENCIES.md (text values, Tables 13–14, Table 12, param claim — never targets)
            PREPROCESSING_NOTES.md (transductive normalisation statement, §H.3)
  experiments/<dataset>/<protocol>/seed_<n>/{config.yaml, train.log, best.pt, last.pt, predictions.npz, metrics.json}
  results/  <dataset>_summary.json, comparison.md
  main.py  requirements.txt  README.md  .gitignore (data_cache, experiments, checkpoints, *.pdf)
```

- **Entry points.**
  - `python main.py --config configs/<ds>.yaml [--seeds 430-439] [--set key=value]`
  - `python scripts/compare_to_paper.py`
  - Data paths live in the configs and point at the existing local folders; data is never copied into git.

### Phases after approval

1. **Phase 2: architecture.** Port the model faithfully, then:
   - Run `verify_parameters.py`, which asserts 931,514 / 947,003 / 955,324 exactly and prints the module breakdown.
   - Run `verify_against_original.py`, which loads the original `Netqmf` read-only (`sys.dont_write_bytecode`), copies its `state_dict` into ours, and asserts identical outputs in eval and train mode on CUDA.
   - Also check FLOPs parity, and check the rank loss and `History` against `crl_utils`.
   - `git init` and commit.
2. **Phase 3: data.**
   - Build the three loaders, the Trento split recovery and the validation checks.
   - Test patch-extraction parity with `createImgCubeGenerator` and augmentation parity with `data_aug_single_batch` (given equal RNG draws).
   - Commit.
3. **Phase 4: training and evaluation.**
   - Run a one-epoch smoke test per dataset, checks on gradient flow and optimizer step, a checkpoint round trip, and recomputation of metrics from the saved predictions.
   - Commit.
4. **Phase 5: benchmarks.**
   - 10 seeds × 3 datasets on the headline protocol, plus the Trento repo-protocol diagnostic.
   - Results table: published, reproduced (mean ± std), and absolute difference for OA, AA, Kappa and per-class accuracy.
   - Write `REPRODUCTION_LOG.md` and commit.
   - I will stop and ask if any critical new ambiguity appears.

## Verification

- `pytest tests/` passes.
- `python scripts/verify_parameters.py` gives exact counts.
- `python scripts/verify_against_original.py` gives max |Δlogits| ≈ 0, or within float tolerance.
- Per-dataset smoke run: `python main.py --config configs/trento.yaml --set train.max_epochs=1`.
- Running a full seed twice gives identical metrics, which tests determinism.
- `compare_to_paper.py` regenerates every metric from `predictions.npz`.
