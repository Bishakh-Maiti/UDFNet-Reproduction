"""Generate results/trento_campaign_report.md from saved campaign outputs only (summaries, per-run metrics.json,
train_log.csv, manifest, validation report). CPU only; reads experiment outputs, writes one markdown file.

    python scripts/trento_campaign_report.py
"""
import csv, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(ROOT, p), encoding="utf-8"))
import yaml
PUB = yaml.safe_load(open(os.path.join(ROOT, "docs", "published_results.yaml"), encoding="utf-8"))["trento"]
A, D = J("results/trento_summary.json"), J("results/trento_released_code_diagnostic_summary.json")
V = J("results/validation_report_trento.json")
M = J("experiments/campaign_manifest.json")
CLS = A["class_names"]
SEEDS = A["seeds"]


def run(group_dir, s):
    d = os.path.join(ROOT, "experiments", "trento", group_dir, f"seed_{s}")
    m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
    log = list(csv.DictReader(open(os.path.join(d, "train_log.csv"), encoding="utf-8")))
    return m, log


def pm(st, d=2):
    return f"{st['mean']:.{d}f} ± {st['std_ddof1']:.{d}f}"


out = []
w = out.append
w("# Trento reproduction campaign: results report")
w("")
w("Generated from saved campaign outputs only (`results/*summary.json`, per-run `metrics.json` / `train_log.csv`, "
  "`experiments/campaign_manifest.json`, `results/validation_report_trento.json`). Std = sample std (ddof = 1) over "
  "10 runs. Kappa is reported ×100. Paper reference: UDFNet column of Table 8 (`docs/published_results.yaml`).")
w("")
w(f"Code: commit `{M['git_commit'][:12]}` plus the uncommitted Phase 4C campaign tools (SHA-256 recorded in the "
  f"manifest). Frozen config hashes: clean `{M['config_hashes']['trento_clean'][:16]}`, diagnostic "
  f"`{M['config_hashes']['trento_diagnostic'][:16]}`.")
w("")

# ---------------------------------------------------------------- Report A
def seed_table(group_dir, set_name, title):
    w(f"| Seed | OA (%) | AA (%) | Kappa (×100) | " + " | ".join(f"{i+1}. {c}" for i, c in enumerate(CLS)) +
      " | Best val epoch | Stop epoch | Best val fused acc | Train (s) | Eval (s) |")
    w("|" + "---|" * (4 + len(CLS) + 5))
    rows = []
    for s in SEEDS:
        m, log = run(group_dir, s)
        e, t = m["evaluation"][set_name], m["training"]
        rows.append((s, 100 * e["OA"]))
        w(f"| {s} | {100*e['OA']:.2f} | {100*e['AA']:.2f} | {100*e['Kappa']:.2f} | " +
          " | ".join(f"{100*x:.2f}" for x in e["per_class_accuracy"]) +
          f" | {t['best_epoch']} | {t['epochs_run']} | {100*t['best_val_fused_acc']:.2f} | "
          f"{m['timing_seconds']['train']:.0f} | {m['timing_seconds']['evaluation']:.0f} |")
    return rows


def summary_block(S, set_name, rows):
    e = S["evaluation"][set_name]
    w("")
    w(f"| | OA (%) | AA (%) | Kappa (×100) | " + " | ".join(f"{i+1}. {c}" for i, c in enumerate(CLS)) + " |")
    w("|" + "---|" * (4 + len(CLS)))
    w(f"| **mean ± std** | **{pm(e['OA'])}** | **{pm(e['AA'])}** | **{pm(e['Kappa_x100'])}** | " +
      " | ".join(pm(c) for c in e["per_class"]) + " |")
    w(f"| min – max | {e['OA']['min']:.2f} – {e['OA']['max']:.2f} | {e['AA']['min']:.2f} – {e['AA']['max']:.2f} | "
      f"{e['Kappa_x100']['min']:.2f} – {e['Kappa_x100']['max']:.2f} | " +
      " | ".join(f"{c['min']:.2f} – {c['max']:.2f}" for c in e["per_class"]) + " |")
    best = max(rows, key=lambda r: r[1]); worst = min(rows, key=lambda r: r[1])
    t = S["training"]; tm = S["timing_seconds_informational"]
    w("")
    w(f"* Best seed (by OA): **{best[0]}** ({best[1]:.2f}); worst seed: **{worst[0]}** ({worst[1]:.2f}).")
    w(f"* Best validation epoch: mean {t['best_epoch']['mean']:.1f} (range {t['best_epoch']['min']:.0f}–"
      f"{t['best_epoch']['max']:.0f}); stop (early-stopping) epoch: mean {t['epochs_run']['mean']:.1f} (range "
      f"{t['epochs_run']['min']:.0f}–{t['epochs_run']['max']:.0f}); stop reasons {t['stop_reasons']}; "
      f"LR reductions {t['lr_reductions_total']}.")
    w(f"* HSI-only OA {pm(e['hsi_only_OA'])} %, radar-only OA {pm(e['radar_only_OA'])} % (same checkpoints).")
    w(f"* Runtime (informational; RTX 4060 Laptop): training {tm['train']['mean']:.0f} s per run "
      f"(total {sum(tm['train']['values'])/60:.1f} min), evaluation {tm['evaluation']['mean']:.0f} s per run "
      f"(total {sum(tm['evaluation']['values'])/60:.1f} min).")


w("## Report A: Group A clean (primary headline; released-code training on the fixed Table-4 split)")
w("")
w(f"10 of 10 runs complete (seeds {SEEDS[0]}–{SEEDS[-1]}); evaluation on the 29,395 fixed test pixels; checkpoint = "
  "first epoch with the maximum fused validation accuracy (released rule).")
w("")
rows_a = seed_table("fixed_split", "test", "A")
summary_block(A, "test", rows_a)
w("")

w("## Report B: Group A DIAGNOSTIC: released-code augment-then-split protocol (NOT a headline result)")
w("")
w("**Diagnostic only, affected by data leakage.** The released protocol augments all labelled pixels and then splits "
  "the augmented samples randomly, so augmented copies of the same original pixel appear in both training/validation "
  "and the released test pool. Per `results/dataset_report.json`, 2,356 distinct pixels feed training/validation, "
  "and 2,239 of them are fixed Table-4 test pixels. These numbers are never combined with Report A.")
w("")
w("### B.1 On the fixed Table-4 test pixels (29,395)")
w("")
rows_d = seed_table("released_code_intended", "test_fixed", "D")
summary_block(D, "test_fixed", rows_d)
w("")
w("### B.2 On all labelled pixels, as the released `mainqmf` scores them (30,214)")
w("")
e2 = D["evaluation"]["eval_all_labelled"]
w(f"OA {pm(e2['OA'])} %, AA {pm(e2['AA'])} %, Kappa {pm(e2['Kappa_x100'])}; per class: " +
  ", ".join(f"{c} {pm(x)}" for c, x in zip(CLS, e2["per_class"])) + ".")
w("")

w("## Report C: Group B (500 epochs, final-epoch model, constant LR): NOT RUN")
w("")
w("Group B was **not executed** because its implementation does not exist yet (verified before the campaign; see "
  "`docs/PHASE4C_EXECUTION_PLAN.md` §13). Missing:")
for x in ["`training/optimizer.py`: no `lr_scheduler.type: none` (raises `ValueError`).",
          "`training/trainer.py`: early stopping cannot be disabled (`int(None)` → `TypeError`); no "
          "`checkpoint_selection` option.",
          "`training/experiment.py`: always evaluates `model_best.pt`; no final-epoch evaluation.",
          "`configs/secondary/*_500ep.yaml`: absent.",
          "Campaign tools: no Group B groups, halt conditions, frozen hashes or A/B cross-check; no Group B tests."]:
    w(f"* {x}")
w("")

w("## Report D: combined comparison with the paper (Trento, Table 8)")
w("")
w("Differences are reproduced − published (percentage points; Kappa ×100 points). The diagnostic column uses the "
  "fixed Table-4 test pixels. A difference alone is not a reproduction verdict.")
w("")
w("| Metric | Paper | Group A clean | Δ clean − paper | Group A diagnostic | Δ diagnostic − paper | Group B | Δ B − paper |")
w("|---|---|---|---|---|---|---|---|")
for lab, pk, sk in (("OA (%)", "OA", "OA"), ("AA (%)", "AA", "AA"), ("Kappa (×100)", "Kappa", "Kappa_x100")):
    p = PUB[pk]; a = A["evaluation"]["test"][sk]; d = D["evaluation"]["test_fixed"][sk]
    w(f"| {lab} | {p['mean']:.2f} ± {p['std']:.2f} | {pm(a)} | {a['mean']-p['mean']:+.2f} | {pm(d)} | "
      f"{d['mean']-p['mean']:+.2f} | not run | — |")
w("")
w("**Per-class accuracy (%)**")
w("")
w("| Class | Paper | Group A clean | Δ clean − paper | Group A diagnostic | Δ diagnostic − paper |")
w("|---|---|---|---|---|---|")
for i, c in enumerate(CLS):
    p = PUB["per_class"][i]; a = A["evaluation"]["test"]["per_class"][i]; d = D["evaluation"]["test_fixed"]["per_class"][i]
    w(f"| {i+1}. {c} | {p:.2f} | {pm(a)} | {a['mean']-p:+.2f} | {pm(d)} | {d['mean']-p:+.2f} |")
w("")
w("Note: the paper does not state its std convention; ours is ddof = 1.")
w("")

# ---------------------------------------------------------------- validation summary
checks = V["checks"]
by = {}
for c in checks:
    by.setdefault(c["check"], [0, 0])
    by[c["check"]][0 if c["passed"] else 1] += 1
w("## Independent validation (`results/validation_report_trento.json`)")
w("")
w(f"Overall: **{'ALL PASSED' if V['all_passed'] else 'FAILURES PRESENT'}** ({sum(v[0] for v in by.values())} checks "
  f"passed, {sum(v[1] for v in by.values())} failed).")
w("")
w("| Check | Passed | Failed |")
w("|---|---|---|")
for k, (p, f) in by.items():
    w(f"| {k} | {p} | {f} |")
w("")

# ---------------------------------------------------------------- saturation facts (for interpretation)
sat = []
for s in SEEDS:
    _, log = run("fixed_split", s)
    acc = [float(r["val_fused_acc"]) for r in log]
    sat.append((s, acc.index(max(acc)) + 1, max(acc)))
dsat = []
for s in SEEDS:
    _, log = run("released_code_intended", s)
    acc = [float(r["val_fused_acc"]) for r in log]
    dsat.append((s, acc.index(max(acc)) + 1, max(acc), len(log)))
w("## Measured validation behaviour")
w("")
w("| Seed | Clean: max val fused acc / first epoch reached | Diagnostic: max val fused acc / first epoch reached |")
w("|---|---|---|")
for (s, e1, a1), (_, e2_, a2, _) in zip(sat, dsat):
    w(f"| {s} | {100*a1:.2f} % / {e1} | {100*a2:.2f} % / {e2_} |")
w("")
# ---------------------------------------------------------------- interpretation (numbers computed here)
def per_seed(group_dir, set_name, key):
    return np.array([100 * run(group_dir, s)[0]["evaluation"][set_name][key] for s in SEEDS])


ca, da = {}, {}
for k in ("OA", "AA", "Kappa"):
    ca[k], da[k] = per_seed("fixed_split", "test", k), per_seed("released_code_intended", "test_fixed", k)
cm = sum(np.array(run("fixed_split", s)[0]["evaluation"]["test"]["confusion_matrix"]) for s in SEEDS)
off = [(cm[i, j], CLS[i], CLS[j]) for i in range(6) for j in range(6) if i != j]
off.sort(reverse=True)
tot = cm.sum(axis=1)
pcA = A["evaluation"]["test"]["per_class"]; pcD = D["evaluation"]["test_fixed"]["per_class"]
gaps = sorted(((pcD[i]["mean"] - pcA[i]["mean"], CLS[i]) for i in range(6)), reverse=True)
pub = {k: PUB[k]["mean"] for k in ("OA", "AA", "Kappa")}
w("## Interpretation")
w("")
w("Labels: **[measured]** = read directly from the saved outputs; **[hypothesis]** = a possible explanation that "
  "these runs do not test.")
w("")
w("**1. Does the released (diagnostic) split behaviour score higher than the clean split?**")
w(f"* [measured] Yes, for every seed: diagnostic OA on the fixed test pixels exceeds clean OA in "
  f"{int((da['OA'] > ca['OA']).sum())}/10 paired seeds. The lowest diagnostic OA ({da['OA'].min():.2f}) is above "
  f"the highest clean OA ({ca['OA'].max():.2f}).")
w("")
w("**2. How large is the difference?**")
w(f"* [measured] Diagnostic − clean (means): OA {da['OA'].mean()-ca['OA'].mean():+.2f}, "
  f"AA {da['AA'].mean()-ca['AA'].mean():+.2f}, Kappa {da['Kappa'].mean()-ca['Kappa'].mean():+.2f}.")
w(f"* [measured] Paired by seed, OA difference: mean {np.mean(da['OA']-ca['OA']):+.2f}, range "
  f"{np.min(da['OA']-ca['OA']):+.2f} to {np.max(da['OA']-ca['OA']):+.2f}.")
w(f"* [measured] Spread across seeds: OA std {ca['OA'].std(ddof=1):.2f} (clean) vs {da['OA'].std(ddof=1):.2f} "
  f"(diagnostic).")
w("* [measured] Largest per-class gains (diagnostic − clean): " +
  ", ".join(f"{c} {g:+.2f}" for g, c in gaps[:3]) + ".")
w("* [measured] The two protocols differ in two respects at once:")
w("  * leakage: 2,239 fixed test pixels have augmented copies in diagnostic training/validation;")
w(f"  * effective training length: diagnostic validation never reaches 100% (max 99.59–99.80 %), so its best "
  f"epochs are 9–28 against 5–8 for clean, where validation reaches 100% in all 10 runs and freezes selection "
  f"under the released strict-`>` rule.")
w("* [hypothesis] Both factors may contribute to the higher diagnostic scores. These runs do not separate their "
  "contributions.")
w("")
w("**3. Does full 500-epoch training improve or reduce performance compared with Group A?**")
w("* Not answerable: Group B was not run (implementation missing; Report C).")
w("")
w("**4. Does the final-epoch model perform differently from the best-validation checkpoint?**")
w("* Not answerable from Group B, which was not run.")
w("* [measured] In Group A clean, the evaluated checkpoint is from epoch 5–8 while training continued to epoch "
  "25–28, with training loss still falling. The last-epoch checkpoints (`checkpoint.pt`) are kept but were **not** "
  "evaluated on the test set, because that is not part of the approved protocol.")
w("")
w("**5. Which classes perform poorly?**")
w(f"* [measured] Clean: Roads {pcA[5]['mean']:.2f} ± {pcA[5]['std_ddof1']:.2f} "
  f"(range {pcA[5]['min']:.2f}–{pcA[5]['max']:.2f}), Ground {pcA[2]['mean']:.2f} ± {pcA[2]['std_ddof1']:.2f}, "
  f"Wood {pcA[3]['mean']:.2f} ± {pcA[3]['std_ddof1']:.2f}.")
w("* [measured] Largest confusions, summed over the 10 clean runs (true → predicted): " +
  "; ".join(f"{a} → {b} {n:,} ({100*n/tot[CLS.index(a)]:.1f} % of {a} test samples)" for n, a, b in off[:4]) + ".")
w(f"* [measured] Diagnostic: Roads is again the lowest ({pcD[5]['mean']:.2f} ± {pcD[5]['std_ddof1']:.2f}).")
w("")
w("**6. How close are the results to the paper's OA, AA and Kappa?**")
w(f"* [measured] Clean: OA {ca['OA'].mean()-pub['OA']:+.2f}, AA {ca['AA'].mean()-pub['AA']:+.2f}, "
  f"Kappa {ca['Kappa'].mean()-pub['Kappa']:+.2f}. The paper's mean lies outside the 95% CI of our mean for all three.")
w(f"* [measured] Diagnostic: OA {da['OA'].mean()-pub['OA']:+.2f}, AA {da['AA'].mean()-pub['AA']:+.2f}, "
  f"Kappa {da['Kappa'].mean()-pub['Kappa']:+.2f}.")
w("* Neither group reproduces Table 8 within the paper's reported std. The diagnostic is much closer, but it is a "
  "leakage-affected protocol and not a valid reproduction of a clean evaluation.")
w("")
w("**7. Are the differences consistent across the 10 seeds?**")
w(f"* [measured] Clean OA is below the paper's 99.76 in {int((ca['OA'] < pub['OA']).sum())}/10 seeds (range "
  f"{ca['OA'].min():.2f}–{ca['OA'].max():.2f}).")
w(f"* [measured] Diagnostic OA is below the paper's mean in {int((da['OA'] < pub['OA']).sum())}/10 seeds (range "
  f"{da['OA'].min():.2f}–{da['OA'].max():.2f}).")
w(f"* [measured] Roads is the lowest class in clean runs in "
  f"{sum(int(np.argmin(run('fixed_split', s)[0]['evaluation']['test']['per_class_accuracy']) == 5) for s in SEEDS)}/10 seeds.")
w("")
w("**8. Unresolved implementation-versus-paper discrepancies**")
for x in [
    "Checkpoint selection and stopping: the paper (Algorithm 1) states 500 epochs with no early stopping or selection; "
    "the released code selects the first epoch with maximum validation accuracy and stops 20 epochs later. On the "
    "clean split this freezes selection at epochs 5–8. Group B (paper Algorithm 1) is not yet implemented.",
    "Evaluation protocol: the released `mainqmf` scores all labelled pixels and the released split leaks augmented "
    "copies across train/test. Which protocol produced Table 8 cannot be determined from the released code. On the "
    "diagnostic runs, the two evaluation sets give almost identical OA (B.1 vs B.2).",
    "The authors' unseeded augmentation draws and their Baidu-hosted input files are unavailable (deterministic "
    "reconstruction with `aug_seed = 430`; Trento LiDAR channel 0 verified against MFT).",
    "The paper's std convention (ddof) is not stated; framework drift (torch 2.0/2.1 → 2.14) means agreement could only "
    "ever be statistical.",
    "Paper-text architecture features (multi-head CCA, learnable α/β fusion) are not in the released code; this "
    "reproduction follows the released architecture, which matches Table 9's parameter counts exactly."]:
    w(f"* {x}")
w("")
open(os.path.join(ROOT, "results", "trento_campaign_report.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("written results/trento_campaign_report.md")
print("clean saturation:", sat)
print("diag saturation:", [(s, e, round(a, 4)) for s, e, a, _ in dsat])
