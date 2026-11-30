# Internal inconsistencies in the UDFNet paper

Recorded for transparency. **None of these values is used as a reproduction target.** The targets are the UDFNet
columns of Tables 5, 6 and 8 only (`docs/published_results.yaml`).

## 1. Text vs. main tables

| Dataset | Quantity | Text (Sec. 4.2.x) | Main table |
|---|---|---|---|
| Berlin | OA / AA / Kappa | 86.37 / 88.95 / 80.05 | 86.38 / 88.89 / 80.07 (Table 5) |
| Trento | AA / Kappa | 99.57 / 99.68 | 99.58 / 99.69 (Table 8) |
| Trento | "Buildings" | 99.01 | 99.02 (Table 8, class 2) |
| Augsburg | "Low Plants" | 98.26 | 98.22 (Table 6, class 4) |

## 2. Berlin class names in the text

Sec. 4.2.1 attributes 71.31% (UDFNet) and 29.98% (SVM) to "Allotment", and 22.11% (SVM) to "Water". In Table 5
those values are in rows 7, 7 and 6. Table 1 numbers the classes 6 = Allotment, 7 = Commercial Area, 8 = Water.
The text therefore maps names to rows inconsistently with Table 1. Our per-class results follow the Table 1
numbering (the label values in the data files).

## 3. Ablation tables vs. main tables

The full-model rows (CCA ✓, UDF ✓) of Table 13, and the HSI+radar rows of Table 14, should equal the main results:

| Dataset | Tables 13/14 full model (OA / AA / Kappa) | Main table |
|---|---|---|
| Berlin | 86.38 / 88.89 / 80.07 | 86.38 / 88.89 / 80.07 ✓ |
| Augsburg | 95.01 / 77.99 / 92.84 | 94.56 / 77.57 / 92.19 ✗ |
| MUUFL | 95.71 / 86.45 / 94.32 | 95.08 / 84.83 / 93.48 ✗ |
| Trento | 99.88 / 99.81 / 99.84 | 99.76 / 99.58 / 99.69 ✗ |

## 4. Table 12 duplicates Table 11

Several rows of Table 12 (MUUFL feature-extractor ablation) are identical to rows of Table 11 (Berlin), e.g.
CNN/ResNet18 = 81.30 / 86.93 / 73.19 and ResNet34/CNN = 79.68 / 83.00 / 70.78 in both.

## 5. Parameter claim vs. Table 9

Sec. 4.3.2 states UDFNet has "approximately 10%–12%" more parameters than AsyFFNet. Table 9 reports UDFNet
0.93–0.96 M and AsyFFNet 1.07–1.09 M, i.e. UDFNet is *smaller*.

## 6. Figures vs. released model

* Fig. 1 draws separate CCA and Classifier boxes per branch; the released model shares them (confirmed by the
  exact parameter count).
* Fig. 1 and the text do not mention the External Attention and SCConv blocks that the released model applies after
  CCA (665,472 parameters, 71% of the Trento model).
* Fig. 2 shows a single-head CCA with a plain residual; Sec. 3.2 (Eqs. 10–11, 13, 15) describes multi-head attention,
  positional encodings, √d_k scaling and LayerNorm. The released code matches Fig. 2.
* Fig. 3 is a belief-mass (evidential) illustration, not the energy-based fusion of Eqs. 16–17.

## 7. Method text vs. released code

* Eq. (16): learnable α_m < 0, β_m ≥ 0. Released code: fixed λ_m = energy/10 (α = −0.1, β = 0), detached.
* Eqs. (18)–(20): windowed mean training loss. Released code: cumulative loss over all epochs (CRL-style History).
* "Regularization Factor used for sparse constraint λ = 0.05" (Sec. 4.2): no such term in the released code
  (it exists in the AsyFFNet code).
