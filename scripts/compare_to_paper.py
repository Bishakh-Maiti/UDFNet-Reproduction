"""Compare aggregated results with the paper (docs/PHASE4C_EXECUTION_PLAN.md Sec. 8) -> results/comparison.md.

    python scripts/compare_to_paper.py

Clean groups are compared ONLY with the UDFNet column of paper Tables 8 / 6 / 5 (docs/published_results.yaml).
Columns: published mean ± std (per-class values are published without std), reproduced mean ± std (ddof=1),
absolute difference (reproduced - published; percentage points, Kappa x100 points), and -- informational only -- the
95 % t-interval of our mean (df = n-1) and whether the published mean lies inside it. No reproduced yes/no verdict.

The Trento released-code diagnostic is reported in a SEPARATE final section, never in the headline tables.
Incomplete summaries are refused unless --allow-incomplete (then every table is marked INCOMPLETE).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_campaign import ROOT, GROUPS  # noqa: E402

import yaml  # noqa: E402
from scipy import stats as sstats  # noqa: E402

PAPER_KEY = {"trento_clean": "trento", "augsburg_clean": "augsburg", "berlin_clean": "berlin"}


def load_summary(results_dir, name, allow_incomplete):
    base = os.path.join(results_dir, os.path.relpath(GROUPS[name]["summary"], "results"))
    for p in (base, base.replace(".json", ".INCOMPLETE.json") if allow_incomplete else None):
        if p and os.path.isfile(p):
            return json.load(open(p, encoding="utf-8"))
    return None


def ci95(st):
    if st["std_ddof1"] is None or st["n"] < 2:
        return None
    h = sstats.t.ppf(0.975, st["n"] - 1) * st["std_ddof1"] / st["n"] ** 0.5
    return st["mean"] - h, st["mean"] + h


def fmt(m, s):
    return f"{m:.2f}" if s is None else f"{m:.2f} ± {s:.2f}"


def row(label, pub_mean, pub_std, st):
    ci = ci95(st)
    inside = "—" if ci is None else ("yes" if ci[0] <= pub_mean <= ci[1] else "no")
    ci_s = "—" if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"
    return (f"| {label} | {fmt(pub_mean, pub_std)} | {fmt(st['mean'], st['std_ddof1'])} | "
            f"{st['mean'] - pub_mean:+.2f} | {ci_s} | {inside} |")


def clean_section(name, s, pub):
    ev = s["evaluation"]["test"]
    lines = [f"## {s['dataset'].capitalize()} — clean fixed-split protocol vs. paper {GROUPS[name]['paper_table']}",
             "", f"Runs: {len(s['seeds'])} (seeds {s['seeds'][0]}–{s['seeds'][-1]}){'' if s['complete'] else ' — **INCOMPLETE**'}; "
             f"test pixels: {ev['n_pixels']:,}; config hash `{s['config_hash'][:16]}`.", "",
             "| Metric | Published (paper) | Reproduced (mean ± std, ddof=1) | Difference | 95 % CI of our mean (info) | Published mean inside CI (info) |",
             "|---|---|---|---|---|---|",
             row("OA (%)", pub["OA"]["mean"], pub["OA"]["std"], ev["OA"]),
             row("AA (%)", pub["AA"]["mean"], pub["AA"]["std"], ev["AA"]),
             row("Kappa (×100)", pub["Kappa"]["mean"], pub["Kappa"]["std"], ev["Kappa_x100"])]
    for k, (cname, pv) in enumerate(zip(s["class_names"], pub["per_class"])):
        lines.append(row(f"{k + 1}. {cname} (%)", pv, None, ev["per_class"][k]))
    t = s["training"]
    lines += ["", f"Training: epochs run {t['epochs_run']['mean']:.1f} (range {t['epochs_run']['min']:.0f}–"
              f"{t['epochs_run']['max']:.0f}); best epoch {t['best_epoch']['mean']:.1f}; stop reasons "
              f"{t['stop_reasons']}; LR reductions {t['lr_reductions_total']}.", ""]
    return lines


def diagnostic_section(s, clean):
    lines = ["---", "", "## DIAGNOSTIC (not a headline result): Trento released-code protocol",
             "", "Reproduces the released code's augment-then-split protocol, **including its intentional train/test "
             "leakage** (augmented copies of the same pixels on both sides of the split). These numbers are never "
             "combined with, or substituted for, the clean results above.", "",
             f"Runs: {len(s['seeds'])}{'' if s['complete'] else ' — **INCOMPLETE**'}; config hash `{s['config_hash'][:16]}`.", "",
             "| Evaluation set | OA (%) | AA (%) | Kappa (×100) | OA − clean Trento OA (protocol effect) |", "|---|---|---|---|---|"]
    for set_name, label in (("test_fixed", "fixed Table-4 test pixels (29,395)"),
                            ("eval_all_labelled", "all labelled pixels, as released mainqmf (30,214)")):
        e = s["evaluation"][set_name]
        diff = "—" if clean is None else f"{e['OA']['mean'] - clean['evaluation']['test']['OA']['mean']:+.2f}"
        lines.append(f"| {label} | {fmt(e['OA']['mean'], e['OA']['std_ddof1'])} | {fmt(e['AA']['mean'], e['AA']['std_ddof1'])} | "
                     f"{fmt(e['Kappa_x100']['mean'], e['Kappa_x100']['std_ddof1'])} | {diff} |")
    return lines + [""]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None,
                    help="default: results/ (complete) or experiments/_progress/ (with --allow-incomplete)")
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)
    if args.results_dir is None:
        args.results_dir = os.path.join(ROOT, "experiments", "_progress") if args.allow_incomplete \
            else os.path.join(ROOT, "results")
    published = yaml.safe_load(open(os.path.join(ROOT, "docs", "published_results.yaml"), encoding="utf-8"))
    lines = ["# UDFNet reproduction: comparison with the published results", "",
             "Published values: UDFNet column of Tables 5, 6 and 8 of the paper only (`docs/published_results.yaml`). "
             "Differences are reproduced − published. The CI columns are informational; no reproduced/not-reproduced "
             "verdict is computed. Timings are informational only (hardware differs from the paper's).", ""]
    any_written, incomplete = False, False
    for name in ("trento_clean", "augsburg_clean", "berlin_clean"):
        s = load_summary(args.results_dir, name, args.allow_incomplete)
        if s is None:
            lines += [f"## {name}: no summary available", ""]
            continue
        incomplete |= not s["complete"]
        lines += clean_section(name, s, published[PAPER_KEY[name]]); any_written = True
    d = load_summary(args.results_dir, "trento_diagnostic", args.allow_incomplete)
    if d is not None:
        incomplete |= not d["complete"]
        lines += diagnostic_section(d, load_summary(args.results_dir, "trento_clean", args.allow_incomplete))
    if not any_written and d is None:
        sys.exit("no summaries found (run scripts/aggregate_runs.py)")
    out = os.path.join(args.results_dir, "comparison.INCOMPLETE.md" if incomplete else "comparison.md")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"written {os.path.relpath(out, ROOT)}")
    write_secondary(args, published)


SECONDARY_PAPER_KEY = {"trento_500ep": "trento"}


def secondary_section(name, s, pub, a):
    """Group B (secondary) vs. the paper, with the difference from Group A clean as an extra column."""
    ev = s["evaluation"]["test"]
    t = s["training"]
    lines = [f"## {s['dataset'].capitalize()} — Group B: 500 epochs, final-epoch model, constant LR "
             f"(secondary analysis) vs. paper {GROUPS[name]['paper_table']}", "",
             f"Runs: {len(s['seeds'])}{'' if s['complete'] else ' — **INCOMPLETE**'}; all runs exactly "
             f"{t['max_epochs']} epochs: {t['all_runs_completed_exactly_max_epochs']}; evaluated checkpoint: "
             f"{t['evaluated_checkpoint']}; config hash `{s['config_hash'][:16]}`.", "",
             "| Metric | Published (paper) | Group B (mean ± std, ddof=1) | Difference B − paper | Group A clean | "
             "Difference B − A |", "|---|---|---|---|---|---|"]

    def r(label, pm, ps, st, ast):
        a_txt = "—" if ast is None else fmt(ast["mean"], ast["std_ddof1"])
        d_a = "—" if ast is None else f"{st['mean'] - ast['mean']:+.2f}"
        return f"| {label} | {fmt(pm, ps)} | {fmt(st['mean'], st['std_ddof1'])} | {st['mean'] - pm:+.2f} | {a_txt} | {d_a} |"
    ae = a["evaluation"]["test"] if a else None
    lines += [r("OA (%)", pub["OA"]["mean"], pub["OA"]["std"], ev["OA"], ae and ae["OA"]),
              r("AA (%)", pub["AA"]["mean"], pub["AA"]["std"], ev["AA"], ae and ae["AA"]),
              r("Kappa (×100)", pub["Kappa"]["mean"], pub["Kappa"]["std"], ev["Kappa_x100"], ae and ae["Kappa_x100"])]
    for k, (cname, pv) in enumerate(zip(s["class_names"], pub["per_class"])):
        lines.append(r(f"{k + 1}. {cname} (%)", pv, None, ev["per_class"][k], ae and ae["per_class"][k]))
    return lines + [""]


def write_secondary(args, published):
    """Group B is reported in its OWN file, never in comparison.md (plan Sec. 13.2)."""
    lines, incomplete, found = ["# UDFNet reproduction: Group B secondary analysis (500 epochs, final-epoch model)", "",
                                "Secondary, post-pilot analysis (docs/PHASE4C_EXECUTION_PLAN.md Sec. 13). It is not "
                                "the headline result and never replaces or adjusts Group A. No reproduced/not-reproduced "
                                "verdict is computed.", ""], False, False
    for name, g in GROUPS.items():
        if g["kind"] != "secondary":
            continue
        s = load_summary(args.results_dir, name, args.allow_incomplete)
        if s is None:
            continue
        found = True
        incomplete |= not s["complete"]
        a = load_summary(args.results_dir, g["group_a_counterpart"], args.allow_incomplete)
        lines += secondary_section(name, s, published[SECONDARY_PAPER_KEY[name]], a)
    if not found:
        return
    out = os.path.join(args.results_dir, "comparison_secondary_500ep.INCOMPLETE.md" if incomplete
                       else "comparison_secondary_500ep.md")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"written {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
