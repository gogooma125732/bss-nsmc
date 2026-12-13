#!/usr/bin/env python3
"""Matched-input comparison of KcELECTRA and lexical TF-IDF on natural NSMC."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
import seaborn as sns

from failure_discovery import make_masks

SLICES = ("all", "any_negation_marker", "any_contrast_marker", "lexical_cue_conflicts_gold", "no_negation_or_contrast_marker", "test_without_exact_train_text_overlap")
CONDITIONS = ("C0_raw", "C1_new_clean", "TFIDF")
COLORS = {"C0_raw": "#24577A", "C1_new_clean": "#B35C37", "TFIDF": "#66874C"}


def paired_ci(a, b, draws=1000, seed=2026):
    delta = a.astype(float)-b.astype(float)
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws)
    for i in range(draws):
        estimates[i] = delta[rng.integers(0, len(delta), len(delta))].mean()
    return float(delta.mean()), float(np.quantile(estimates, .025)), float(np.quantile(estimates, .975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--raw-train", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--tfidf-predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figures", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True); args.figures.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(args.test, sep="\t", quoting=csv.QUOTE_NONE, dtype={"id": str}).dropna(subset=["document"]).reset_index(drop=True)
    raw = pd.read_csv(args.raw_train, sep="\t", dtype={"id": str})
    masks, lexical_prediction = make_masks(test)
    masks["all"] = np.ones(len(test), dtype=bool)
    masks["test_without_exact_train_text_overlap"] = ~test.document.isin(set(raw.document)).to_numpy()
    prediction = {}
    for condition in CONDITIONS[:2]:
        for seed in (0, 1, 2):
            p = pd.read_csv(args.predictions / f"predictions_{condition}_seed{seed}.csv", dtype={"id": str})
            if not p.id.equals(test.id) or not p.label.equals(test.label): raise ValueError("Prediction ID/label alignment failed")
            prediction[condition, seed] = p.prediction.to_numpy()
    tfidf = pd.read_csv(args.tfidf_predictions, dtype={"id": str})
    if not tfidf.id.equals(test.id) or not tfidf.label.equals(test.label): raise ValueError("TF-IDF alignment failed")
    prediction["TFIDF", -1] = tfidf.prediction.to_numpy()
    y = test.label.to_numpy()
    rows, pair_rows = [], []
    for name in SLICES:
        mask = masks[name]
        for condition in CONDITIONS:
            seeds = (0, 1, 2) if condition != "TFIDF" else (-1,)
            for seed in seeds:
                p = prediction[condition, seed]
                row = {"slice": name, "condition": condition, "seed": seed, "n": int(mask.sum()),
                       "accuracy": float((p[mask] == y[mask]).mean()),
                       "errors": int((p[mask] != y[mask]).sum())}
                if name == "lexical_cue_conflicts_gold":
                    row["follows_lexical_cue_rate"] = float((p[mask] == lexical_prediction[mask]).mean())
                rows.append(row)
        for comparator in ("C1_new_clean", "TFIDF"):
            x = np.stack([prediction["C0_raw", s][mask] == y[mask] for s in (0, 1, 2)])
            if comparator == "TFIDF":
                z = np.stack([prediction["TFIDF", -1][mask] == y[mask] for _ in (0, 1, 2)])
            else:
                z = np.stack([prediction[comparator, s][mask] == y[mask] for s in (0, 1, 2)])
            row_delta = (x.astype(float)-z.astype(float)).mean(axis=0)
            rng = np.random.default_rng(2026)
            boot = np.empty(1000)
            for i in range(len(boot)):
                boot[i] = row_delta[rng.integers(0, len(row_delta), len(row_delta))].mean()
            pair_rows.append({"slice": name, "comparison": "C0 minus "+comparator,
                              "n": int(mask.sum()), "delta_accuracy": float(row_delta.mean()),
                              "test_row_ci_low": float(np.quantile(boot, .025)),
                              "test_row_ci_high": float(np.quantile(boot, .975)),
                              "seed_deltas": json.dumps((x.mean(axis=1)-z.mean(axis=1)).tolist())})
    metrics = pd.DataFrame(rows); paired = pd.DataFrame(pair_rows)
    metrics.to_csv(args.out / "natural_shortcut_metrics.csv", index=False)
    paired.to_csv(args.out / "natural_paired_comparisons.csv", index=False)

    plt.style.use(["science", "no-latex"])
    sns.set_palette(list(COLORS.values()))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
    chosen = ("all", "any_negation_marker", "any_contrast_marker", "lexical_cue_conflicts_gold")
    labels = ("All test", "Negation marker", "Contrast marker", "Lexical cue vs gold")
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    for j, condition in enumerate(CONDITIONS):
        for i, name in enumerate(chosen):
            vals = metrics[metrics.slice.eq(name) & metrics.condition.eq(condition)].accuracy.to_numpy()*100
            x = i + (j-1)*.22
            if len(vals) > 1:
                ax.errorbar(x, vals.mean(), yerr=vals.std(ddof=1), fmt="o", capsize=3,
                            color=COLORS[condition], label=condition if i == 0 else None)
            else:
                ax.scatter(x, vals[0], color=COLORS[condition], label=condition if i == 0 else None)
    ax.set_xticks(range(len(chosen)), labels, rotation=12, ha="right")
    ax.set_ylabel("Accuracy (%)"); ax.set_title("Natural NSMC slices · same test inputs")
    ax.tick_params(top=False, right=False); ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.27))
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(args.figures / f"natural_shortcut_comparison.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    lines = ["# Natural NSMC shortcut-sensitive comparison", "",
             "C0/C1 KcELECTRA (three seeds) and a fixed character TF-IDF model evaluated on identical official-test rows. No test-based model tuning was performed.",
             "", "| Slice | n | C0 accuracy mean ± seed SD | C1 accuracy mean ± seed SD | TF-IDF accuracy | C0−TF-IDF test-row 95% CI |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in chosen:
        a = metrics[metrics.slice.eq(name)]; c0 = a[a.condition.eq("C0_raw")].accuracy
        c1 = a[a.condition.eq("C1_new_clean")].accuracy; tf = a[a.condition.eq("TFIDF")].accuracy.iloc[0]
        q = paired[paired.slice.eq(name) & paired.comparison.eq("C0 minus TFIDF")].iloc[0]
        lines.append(f"| {name} | {int(a.n.iloc[0]):,} | {c0.mean()*100:.2f} ± {c0.std(ddof=1)*100:.2f}% | {c1.mean()*100:.2f} ± {c1.std(ddof=1)*100:.2f}% | {tf*100:.2f}% | [{q.test_row_ci_low*100:+.2f}, {q.test_row_ci_high*100:+.2f}] pp |")
    a = metrics[metrics.slice.eq("lexical_cue_conflicts_gold")]
    lines += ["", "## Lexical-cue conflict heuristic", "",
              f"The hand-written lexicon disagrees with the NSMC label on {int(a.n.iloc[0]):,} rows. Prediction following this cue: C0 {a[a.condition.eq('C0_raw')].follows_lexical_cue_rate.mean()*100:.2f}%, C1 {a[a.condition.eq('C1_new_clean')].follows_lexical_cue_rate.mean()*100:.2f}%, TF-IDF {a[a.condition.eq('TFIDF')].follows_lexical_cue_rate.iloc[0]*100:.2f}%.",
              "This subset is selected by a small, hand-written lexicon. Some official labels are plausibly ambiguous or inconsistent, and model agreement with the lexicon is not proof of a shortcut. Confidence intervals resample test rows conditional on the trained seeds; they do not cover training-seed uncertainty.",
              "", "Figure `natural_shortcut_comparison` was generated with Matplotlib/SciencePlots as PNG/PDF/SVG."]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines)+"\n")
    print(args.report, flush=True)


if __name__ == "__main__": main()
