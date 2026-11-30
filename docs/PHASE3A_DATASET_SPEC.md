# Phase 3A: dataset pipeline specification (final, for approval)

Status: **approved 2026-11-30, including Section 4.2.** Implemented in Phase 3B (`datasets/`).

Decisions recorded 2026-11-30:
* **Decision A, option 1:** validation is augmented ×3.
* **Decision B, option 1:** one shared augmentation realisation, `aug_seed = 430` for all ten runs.

All measurements below come from the read-only audit (`phase3_audit.py`, scratchpad) and the synthetic
augmentation-equivalence demo (`aug_rng_demo.py`, scratchpad). Neither wrote any file.

Section references starting with "§H" point to `docs/PHASE1_AUDIT.md`.

---

## 1. Inputs (measured)

| | Trento | Augsburg | Berlin |
|---|---|---|---|
| HSI file / variable | `Italy_hsi.mat` / `data` | `data_HS_LR.mat` / `data_HS_LR` | `data_HS_LR.mat` / `data_HS_LR` |
| HSI raw | 166×600×63, float32, 6–6427 | 332×485×180, uint16, 25–14998 | 1723×476×244, float64, −0.0274–0.7414 |
| Radar file / variable | `Italy_lidar.mat` / `data`, **channel 0** (§H.1) | `data_SAR_HR.mat` / `data_SAR_HR` | `data_SAR_HR.mat` / `data_SAR_HR` |
| Radar raw (as used) | 166×600 float32, 0–20.15 | 332×485×4 float64, −103.96–1726.33 | 1723×476×4 float64, 9.9e-6–5404.48 |
| Label source | `allgrd.mat` / `mask_test` (uint8) + fixed split recovered from MFT files (§H.1) | `TrainImage` (uint8), `TestImage` (float32, all integral) | `TrainImage`, `TestImage` (uint8) |
| NaN / Inf | 0 / 0 | 0 / 0 | 0 / 0 |
| Co-registration (H×W equal for HSI, radar, labels) | ✓ | ✓ | ✓ |
| Label values | 0 (background) and 1–6 | 0 and 1–7 | 0 and 1–8 |
| Train pixels per class | 129/125/105/154/184/122 = 819 | 146/264/21/248/52/7/23 = 761 | 443/423/499/376/331/280/298/170 = 2,820 |
| Test pixels per class | 3905/2778/374/8969/10317/3052 = 29,395 | 13361/30065/3830/26609/523/1638/1507 = 77,533 | 54511/268219/19067/58906/17095/13025/24526/6502 = 461,851 |
| Matches paper table | Table 4 ✓ | Table 2 ✓ | Table 1 ✓ |
| Train ∩ test | 0 | 0 | 0 |
| Unused file | — | `data_DSM.mat` (paper uses HSI + SAR only) | — |

## 2. Preprocessing: released code, preserved exactly

### 2.1 Normalisation

`minmax_normalize(a) = (a − np.min(a)) / (np.max(a) − np.min(a))`, from `data_loader.py` and `main_test.py`:
* global over the whole image and all bands, once per modality;
* applied to each array exactly as `scipy.io.loadmat` returns it.

The arithmetic therefore follows the source dtype:

| Dataset | Arithmetic |
|---|---|
| Trento | float32 |
| Augsburg | uint16 subtraction (no underflow), then float64 division |
| Berlin | float64 |

* **Trento LiDAR:** channel 0 is normalised as a 2-D array, then reshaped to H×W×1 (the original order).
* **Augsburg and Berlin SAR:** normalised jointly over all 4 channels.
* **Berlin chunking:** the HSI is normalised in row chunks, using the same global `amin`/`amax` scalars. The result is
  bit-identical to the full-array formula: verified with `np.array_equal` on Trento and Augsburg, and true for Berlin
  because every operation is element-wise. There are **no numerical differences**.

### 2.2 Precision

Values are written into a float32 zero-padded cube, as `addZeroPadding` does in `data_loader.py`. Measured
max |x − float32(x)| over each whole image:

| | Trento | Augsburg | Berlin |
|---|---|---|---|
| HSI | 0 | 2.98e-8 | 2.98e-8 |
| Radar | 0 | 1.31e-8 | 7.31e-9 |

### 2.3 Patches

* Patch size 11 for all datasets (released default; Table 9 FLOPs imply 11).
* Zero padding with margin 5.
* Window `padded[i:i+11, j:j+11, :]`, centred on pixel (i, j), stored in HWC layout.
* Converted to CHW (`permute(0, 3, 1, 2)`) only when building tensors, as in `main.py`.

### 2.4 Augmentation (`data_aug_single_batch`)

Per augmented pixel, the original call order is:
1. `noise = np.random.normal(0, 0.02, hsi.shape)`
2. `noise_sar = np.random.normal(0, 0.02, sar.shape)`
3. `k = np.random.randint(4)`

Each pixel produces three variants, in this order:
1. the original patch;
2. `flip(hsi + noise, axis=1)` and `flip(sar + noise_sar, axis=1)`: a width flip, noise added in float64;
3. `rot90(hsi, k)` and `rot90(sar, k)`: H–W plane, with `k` shared by both modalities.

Patches are cast to float32 and labels to int8, then to int64. Augmentation is offline: each realisation is fixed for
the whole run. The 25% chance that `k = 0` (variant 3 duplicates variant 1) is preserved.

### 2.5 Labels

File value v ∈ 1..K maps to class index v − 1 (the original's `tgt − 1`). Class names follow paper Tables 1, 2 and 4
by label value. The Berlin text/table naming conflict is recorded in `PAPER_INCONSISTENCIES.md`.

## 3. Clean fixed-split protocol (headline)

Steps, in order:
1. **Fixed pixel sets:** train and test pixels come from TrainImage/TestImage (Augsburg, Berlin) or from the
   recovered MFT coordinates (Trento).
2. **Pixel-level train/validation split, BEFORE any augmentation:**
   `train_test_split(pixel_indices, test_size=0.2, random_state=128, stratify=labels)`, with training pixels in
   row-major order. Every original pixel belongs to exactly one subset.
3. **Augmentation of the training subset:** ×3, using the training stream (§4.2).
4. **Augmentation of the validation subset:** ×3, using the validation stream (§4.2), independently of the training
   subset. Every variant of a validation pixel stays in validation.
5. **Test set:** the fixed test pixels in row-major order (`np.where`, as in `mainqmf`). **Never augmented.** Patches are
   extracted lazily; materialising them would need 0.9 / 6.9 / 55.4 GB for Trento / Augsburg / Berlin.

Resulting sets (per-class counts listed in class order 1..K):

| | Training pixels → samples | Validation pixels → samples | Test pixels |
|---|---|---|---|
| Trento | 655 [103,100,84,123,147,98] → 1,965 | 164 [26,25,21,31,37,24] → 492 | 29,395 |
| Augsburg | 608 [117,211,17,198,41,6,18] → 1,824 | 153 [29,53,4,50,11,1,5] → 459 | 77,533 |
| Berlin | 2,256 [355,338,399,301,265,224,238,136] → 6,768 | 564 [88,85,100,75,66,56,60,34] → 1,692 | 461,851 |

**Statement for DEVIATIONS.md.** The validation set keeps the released code's behaviour of containing three augmented
variants per validation pixel. Unlike the released code (defect D4), the split is made at pixel level before
augmentation, so no original pixel contributes samples to both training and validation.

## 4. Augmentation randomness

### 4.1 Mechanism (lazy, exact)

* For each stream, a `numpy.random.RandomState(seed)` walks its pixels in row-major order. This is the same MT19937
  stream as `np.random.seed(seed)` followed by `np.random.*` calls.
* Before each pixel, the stream state is recorded with `get_state()`. This includes MT19937's cached second Gaussian.
  The stream is then advanced by that pixel's three draws, in the original call order.
* A sample (pixel, variant) is regenerated on demand by `set_state()` followed by the same three draws.
* Memory is about 2.5 KB of state per augmented pixel, not the patches themselves.

### 4.2 Streams

| Protocol / subset | Stream | Pixels walked (row-major) |
|---|---|---|
| Clean: training subset | `RandomState(aug_seed)` = `np.random.seed(430)` | training-subset pixels |
| Clean: validation subset | `RandomState([aug_seed, 1])` (independent MT19937 initialisation by array) | validation-subset pixels |
| Released-code diagnostic (Trento) | `RandomState(aug_seed)` | **all** labelled pixels, before any split (original order) |

* `aug_seed = 430` for all ten runs and all three datasets.
* Each dataset has its own streams: they are built only from that dataset's pixels, in that dataset's run.
* `[aug_seed, 1]` is an implementation choice needed to make the validation stream independent of the training stream.
  The paper and the code are silent on it, because the released code augments before splitting.

### 4.3 Verified equivalence (synthetic demo; to become permanent tests)

| Check | Result |
|---|---|
| A. Batch sizes 1, 7, 50, 64, 97 give the same sequence for the original `data_aug_single_batch` (batching only groups calls) | identical |
| B. Lazy regeneration vs. materialised sequential pass: HSI, radar, labels; dtype, shape, values | identical |
| C. Lazy regeneration vs. the **original** `data_aug_single_batch` (compiled from `data_loader.py` line 105), same patches, seed and call order | identical |
| D. Random-access order of the lazy path | identical |
| E. Diagnostic: lazy index pipeline vs. original functions on materialised arrays (augment all → first `splitTrainTestSet` (line 49) → stratified 20% validation) | identical; the original's train/test leakage is preserved (26/97 synthetic pixels) |

All checks were run for seeds 430, 431 and 439.

### 4.4 Seeds (Decision B)

| Seed | Value | Controls |
|---|---|---|
| `aug_seed` | 430 (fixed) | the single shared augmentation realisation |
| Run (training) seeds | 430–439 | `torch`/`numpy`/`random` seeding for weight initialisation and data shuffling (Phase 4) |
| Validation split | `random_state=128` | fixed |

**Statement for DEVIATIONS.md.**
* The released `data_loader.py` never seeds `np.random` and runs as a separate, cache-once script, so the authors'
  augmentation draws came from OS entropy and **cannot be recovered**.
* `aug_seed = 430` gives a **deterministic reconstruction of the released cache-once workflow**: one augmentation
  realisation shared by all runs, with runs differing only in training seed.
* Our runs are exactly reproducible. Agreement with the paper can only be statistical (mean ± std over runs), never
  bit-for-bit.
* Sharing one realisation across runs is an inference from the released workflow. The paper does not say how its
  10 runs were produced.

## 5. Released-code diagnostic (Trento only)

* Implemented exactly as §H.2 R1–R10, in a separate module and config (`configs/trento_repo_protocol.yaml`).
* Augmentation is applied to all labelled pixels, before the de-shadowed per-class split. That split is followed by
  the stratified 20% validation split on augmented samples, exactly as in the released code.
* The original leakage is reproduced on purpose.
* Evaluation runs on (a) all labelled pixels, as `mainqmf` does, and (b) the fixed test pixels.
* Outputs are tagged `released_code_intended` and are never used as headline results.

## 6. Transductive footprint (recorded per run, §H.3)

The global min/max scalars are partly set by test-pixel covariates (no labels are used).

| | Trento | Augsburg | Berlin |
|---|---|---|---|
| HSI min / max located at | test / unlabelled | test / unlabelled | unlabelled / test |
| Radar min / max located at | unlabelled / unlabelled | unlabelled / test | unlabelled / test |
| Test pixels inside ≥1 training 11×11 window | 3,968 (13.50%) | 10,896 (14.05%) | 10,697 (2.32%) |

**Inherited SAR scale effect (recorded, not changed).** After joint min-max, the normalised span of each SAR channel is:

| Dataset | ch0 | ch1 | ch2 | ch3 |
|---|---|---|---|---|
| Augsburg | 0.154 | 1.0 | 0.0064 | 0.00056 |
| Berlin | 0.062 | 1.0 | 0.022 | 0.000185 |

Several channels span less than the augmentation noise σ = 0.02.

## 7. Paper-versus-code discrepancies (dataset)

1. **Split.** The paper uses the fixed splits of [26, 36]; the released code augments, then splits randomly, then scores
   all labelled pixels. Headline = fixed split; diagnostic = released protocol.
2. **Undocumented steps.** The paper never mentions augmentation, normalisation or patch size. Fig. 12 suggests an
   optimum of about 9 for Augsburg and Berlin, but the Table 9 FLOPs imply 11 everywhere; the code default 11 is used.
3. **Trento LiDAR** is a single source in the paper, but the scene file has 2 channels. Channel 0 is verified (§H.1).
4. **Augsburg DSM** exists in the data, but the paper uses HSI + SAR, so it is not used.
5. **Augsburg and Berlin pipelines** are absent from the released code. `main_test.py` states only their band counts
   (180/4 and 244/4, matching our files). Its file keys and `reshape(166, 600, 1)` are Trento-only.
6. **Berlin class names** in the text conflict with Table 1. Label values are followed.

## 8. Phase 3B implementation plan (on approval)

* `datasets/preprocessing.py`: verbatim ports and chunked normalisation.
* `datasets/augmentation.py`: RNG-state streams and lazy regeneration.
* `datasets/base.py`: lazy train/validation/test patch datasets.
* `datasets/trento.py`, `augsburg.py`, `berlin.py`, `dataset_registry.py`: loaders.
* `datasets/trento_split.py`: §H.1 recovery, cached to the git-ignored `data_cache/` with SHA-256 of its inputs.
* `datasets/repo_protocol.py`: the diagnostic.
* `datasets/validation.py`: checks run at every load.
* `scripts/inspect_datasets.py`: the Phase 3C report.
* `tests/test_datasets.py` and `tests/test_augmentation.py`:
  * checks A–E on synthetic and real patches;
  * parity with the original `minmax_normalize`, `addZeroPadding`, `createPosWithoutZero`,
    `createImgCubeGenerator`, `data_aug_single_batch` and the first `splitTrainTestSet`, all compiled from
    `data_loader.py` via AST;
  * `main_test` extraction parity;
  * split counts, disjointness, determinism and the validation checks.

No changes to the models, losses, config hyperparameters or `UDFNet-Original`. The configs only gain the `aug_seed`
key, and `docs/DEVIATIONS.md` gains the statements in §3 and §4.4.

## 9. Unresolved (non-critical)

1. The authors' Baidu files cannot be byte-compared. Counts, band numbers and dimensions match the code and the paper.
2. How the authors produced their Augsburg and Berlin results cannot be determined: the released pipeline is
   Trento-only and would need about 165 GB of cached patches for Berlin.
3. The authors' augmentation draws are unrecoverable (unseeded, §4.4).
