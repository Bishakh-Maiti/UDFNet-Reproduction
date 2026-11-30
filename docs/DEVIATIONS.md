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

## Training schedule (to be completed in Phase 4)

| Item | Label | Detail |
|---|---|---|
| `max_epochs = 500`, seeds 430–439 | [inference] | Paper: 500 epochs, seed 430, 10 runs (seeds unspecified). |
| `ReduceLROnPlateau(max, 50, 0.3)` without `verbose` | [preserved]/[impl] | Inert: can never fire before early stopping (patience 20); LR stays 1e-4 (audit H.6). `verbose` no longer exists in torch 2.14. |

## Data and protocol (to be completed in Phase 3)

See audit Sec. E, H.1–H.3.
