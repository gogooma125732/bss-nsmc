#!/usr/bin/env python3
"""Report controlled NSMC results and generate publication-ready Matplotlib figures."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401; registers SciencePlots styles
import numpy as np
import pandas as pd

CONDITIONS = ("C0_raw", "C1_new_clean", "C2_size_matched")
SEEDS = (0, 1, 2)
COLORS = {"C0_raw": "#375A7F", "C1_new_clean": "#087E68", "C2_size_matched": "#A15D24"}
SHORT = {"C0_raw": "Raw", "C1_new_clean": "Cleaned", "C2_size_matched": "Size-matched"}


def save_figure(fig, stem):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + suffix), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def paired_bootstrap(a, b, draws=2000, seed=2026):
    """Paired test-row bootstrap, conditional on the three trained seeds."""
    if a.shape != b.shape:
        raise ValueError("Prediction arrays do not align")
    difference = a.astype(np.float32) - b.astype(np.float32)
    row_delta = difference.mean(axis=0)
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws)
    for i in range(draws):
        index = rng.integers(0, len(row_delta), size=len(row_delta))
        estimates[i] = row_delta[index].mean()
    return {"delta": float(row_delta.mean()), "ci_low": float(np.quantile(estimates, .025)),
            "ci_high": float(np.quantile(estimates, .975)), "draws": draws,
            "interpretation": "test-row sampling only; conditional on the three trained seeds"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--figures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    records = {(c, s): json.loads((args.results / f"{c}_seed{s}.json").read_text())
               for c in CONDITIONS for s in SEEDS}
    rows = []
    for c in CONDITIONS:
        for s in SEEDS:
            r = records[c, s]
            rows.append({"condition": c, "seed": s, "test_n": r["test"]["n"],
                         "test_accuracy": r["test"]["accuracy"], "test_macro_f1": r["test"]["macro_f1"],
                         "nonoverlap_accuracy": r["test_without_exact_train_text_overlap"]["accuracy"],
                         "negation_n": r["slices"]["negation_marker"]["n"],
                         "negation_accuracy": r["slices"]["negation_marker"]["accuracy"],
                         "contrast_n": r["slices"]["contrast_marker"]["n"],
                         "contrast_accuracy": r["slices"]["contrast_marker"]["accuracy"],
                         "validated_pairs": r.get("diagnostic_pair_count_validated", 0)})
    frame = pd.DataFrame(rows)
    frame.to_csv(args.results / "behavioral_metrics.csv", index=False)
    summary = {}
    for c in CONDITIONS:
        subset = frame[frame.condition.eq(c)]
        summary[c] = {key: {"mean": float(subset[key].mean()), "sd": float(subset[key].std(ddof=1)),
                            "values": subset[key].tolist()}
                      for key in ("test_accuracy", "test_macro_f1", "nonoverlap_accuracy",
                                  "negation_accuracy", "contrast_accuracy")}
    predictions = {}
    for c in CONDITIONS:
        for s in SEEDS:
            p = pd.read_csv(args.results / f"predictions_{c}_seed{s}.csv", usecols=["id", "document", "label", "prediction"], dtype={"id": str})
            if predictions:
                reference = next(iter(predictions.values()))
                if not p.id.equals(reference.id) or not p.label.equals(reference.label) or not p.document.equals(reference.document):
                    raise ValueError("Test prediction rows are not aligned")
            predictions[c, s] = p
    reference = predictions["C0_raw", 0]
    cases = reference[["id", "document", "label"]].copy()
    transition_rows = []
    for s in SEEDS:
        raw_correct = predictions["C0_raw", s].prediction.eq(reference.label)
        clean_correct = predictions["C1_new_clean", s].prediction.eq(reference.label)
        cases[f"raw_seed{s}_correct"] = raw_correct.to_numpy()
        cases[f"clean_seed{s}_correct"] = clean_correct.to_numpy()
        transition_rows.append({"seed": s, "both_correct": int((raw_correct & clean_correct).sum()),
                                "clean_only_correct": int((~raw_correct & clean_correct).sum()),
                                "raw_only_correct": int((raw_correct & ~clean_correct).sum()),
                                "both_wrong": int((~raw_correct & ~clean_correct).sum())})
    transitions = pd.DataFrame(transition_rows)
    transitions.to_csv(args.results / "error_transitions.csv", index=False)
    cases["clean_consensus_gain"] = cases[[f"clean_seed{s}_correct" for s in SEEDS]].all(axis=1) & ~cases[[f"raw_seed{s}_correct" for s in SEEDS]].any(axis=1)
    cases["raw_consensus_gain"] = cases[[f"raw_seed{s}_correct" for s in SEEDS]].all(axis=1) & ~cases[[f"clean_seed{s}_correct" for s in SEEDS]].any(axis=1)
    cases[cases.clean_consensus_gain | cases.raw_consensus_gain].to_csv(args.results / "consensus_error_cases.csv", index=False)
    paired = {}
    for comparator in ("C0_raw", "C2_size_matched"):
        clean_correct = np.stack([predictions["C1_new_clean", s].prediction.to_numpy() == predictions["C1_new_clean", s].label.to_numpy() for s in SEEDS])
        other_correct = np.stack([predictions[comparator, s].prediction.to_numpy() == predictions[comparator, s].label.to_numpy() for s in SEEDS])
        paired[comparator] = paired_bootstrap(clean_correct, other_correct)
        paired[comparator]["seed_deltas"] = (clean_correct.mean(axis=1) - other_correct.mean(axis=1)).tolist()
    (args.results / "summary.json").write_text(json.dumps({"summary": summary, "paired": paired}, indent=2))

    plt.style.use(["science", "no-latex"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    for ax, key, title in ((axes[0], "test_accuracy", "Accuracy"), (axes[1], "test_macro_f1", "Macro-F1")):
        for i, c in enumerate(CONDITIONS):
            vals = np.array(summary[c][key]["values"]) * 100
            ax.scatter(i + np.array([-.08, 0, .08]), vals, color=COLORS[c], s=29, zorder=3)
            ax.errorbar(i, vals.mean(), yerr=vals.std(ddof=1), fmt="D", color=COLORS[c],
                        capsize=5, markersize=6, linewidth=1.5, zorder=4)
        ax.set_xticks(range(3), [SHORT[c] for c in CONDITIONS])
        ax.set_ylabel("Official NSMC test (%)")
        ax.set_title(title + " · mean ± seed SD")
        ax.grid(axis="y", alpha=.2)
        ax.text(.01, -.25, "Points: individual seeds (n=3)", transform=ax.transAxes, fontsize=8, color="#555")
    save_figure(fig, args.figures / "test_performance")

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for i, c in enumerate(("C0_raw", "C2_size_matched")):
        item = paired[c]
        ax.plot([item["ci_low"] * 100, item["ci_high"] * 100], [i, i], color=COLORS[c], lw=2.5)
        ax.scatter(item["delta"] * 100, i, color=COLORS[c], s=60, zorder=3)
        for offset, value in zip((-.16, 0, .16), item["seed_deltas"]):
            ax.scatter(value * 100, i + offset, facecolors="none", edgecolors=COLORS[c], s=30, zorder=4)
    ax.axvline(0, color="#444", lw=1)
    ax.set_yticks((0, 1), ("Cleaned − raw", "Cleaned − size-matched"))
    ax.set_xlabel("Paired test accuracy difference (percentage points)")
    ax.set_title("Paired comparison · 95% test-row bootstrap interval")
    ax.set_ylim(-.5, 1.5)
    ax.grid(axis="x", alpha=.2)
    save_figure(fig, args.figures / "paired_accuracy_difference")

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for c in CONDITIONS:
        series = []
        for s in SEEDS:
            history = json.loads((args.runs / f"{c}_seed{s}" / "history.json").read_text())
            series.append([item["macro_f1"] * 100 for item in history])
        steps = [item["step"] for item in history]
        values = np.array(series)
        ax.plot(steps, values.mean(axis=0), label=SHORT[c], color=COLORS[c], marker="o")
        ax.fill_between(steps, values.mean(axis=0)-values.std(axis=0, ddof=1),
                        values.mean(axis=0)+values.std(axis=0, ddof=1), color=COLORS[c], alpha=.15)
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.set_title("Validation trajectory · mean ± seed SD")
    ax.grid(alpha=.2); ax.legend(frameon=False)
    save_figure(fig, args.figures / "validation_trajectory")

    n_test = records["C0_raw", 0]["test"]["n"]
    n_overlap = records["C0_raw", 0]["test_exact_train_text_overlap_rows"]
    n_negation = records["C0_raw", 0]["slices"]["negation_marker"]["n"]
    n_contrast = records["C0_raw", 0]["slices"]["contrast_marker"]["n"]
    lines = ["# Cleaning-control evaluation", "", f"The official NSMC test contains {n_test:,} evaluated rows. Checkpoints were selected by validation macro-F1 across seeds 0, 1, and 2. Exact train-text overlap affects {n_overlap:,} test rows; {n_negation:,} rows contain a negation marker and {n_contrast:,} contain a contrast marker.",
             "", "| Condition | Test accuracy, mean ± seed SD | Macro-F1, mean ± SD | Accuracy excluding exact train-text overlap | Negation-marker accuracy | Contrast-marker accuracy |",
             "|---|---:|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        def fmt(k):
            x = summary[c][k]
            return f"{x['mean']*100:.2f} ± {x['sd']*100:.2f}%"
        lines.append(f"| {c} | {fmt('test_accuracy')} | {fmt('test_macro_f1')} | {fmt('nonoverlap_accuracy')} | {fmt('negation_accuracy')} | {fmt('contrast_accuracy')} |")
    lines.extend(["", "## Paired comparisons", ""])
    for c in ("C0_raw", "C2_size_matched"):
        x = paired[c]
        deltas = ", ".join(f"{v*100:+.2f}" for v in x["seed_deltas"])
        lines.append(f"- C1 − {c}: mean {x['delta']*100:+.2f} pp; paired test-row bootstrap 95% CI [{x['ci_low']*100:+.2f}, {x['ci_high']*100:+.2f}] pp; seed-specific differences {deltas} pp.")
    lines.extend(["", "## C0–C1 error transitions", "", "| Seed | Correct only with C1 | Correct only with C0 | Correct with both | Wrong with both |", "|---:|---:|---:|---:|---:|"])
    for row in transition_rows:
        lines.append(f"| {row['seed']} | {row['clean_only_correct']:,} | {row['raw_only_correct']:,} | {row['both_correct']:,} | {row['both_wrong']:,} |")
    lines.append(f"Across all three seeds, {int(cases.clean_consensus_gain.sum()):,} rows were correct only with C1 and {int(cases.raw_consensus_gain.sum()):,} only with C0. Row-level texts, labels, and seed-specific correctness are retained locally in `results/consensus_error_cases.csv` and are not included in the public repository. These cases have not received phenomenon-specific human validation.")
    lines.extend(["", "## Interpretation and limitations", "", "- C1 applies a newly specified policy: remove exact-text groups with conflicting labels, then deduplicate remaining exact texts. It does not reproduce a historical cleaning pipeline.",
                  "- Bootstrap intervals reflect test-row sampling conditional on the three trained seeds; they do not fully capture uncertainty across new training seeds.",
                  "- Negation and contrast subsets are identified by regular-expression markers, without semantic gold-label validation.",
                  "- Separate diagnostic pairs remain provisional and are excluded from gold-label quantitative metrics.",
                  "- This script generates `figures/test_performance`, `figures/paired_accuracy_difference`, and `figures/validation_trajectory` with Matplotlib/SciencePlots in PNG, PDF, and SVG formats."])
    args.out.write_text("\n".join(lines) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
