#!/usr/bin/env python3
"""Descriptive NSMC negation/contrast failure audit for existing checkpoints."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401; registers SciencePlots styles
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

PHENOMENA = {
    "short_an": r"(?<!\S)안\s+",
    "long_ji_anh": r"지\s*않",
    "inability_mot": r"(?<!\S)못\s+|지\s*못",
    "lexical_negation": r"없|아니|아닌",
    "contrast_jiman": r"지만",
    "contrast_neunde": r"는데",
    "contrast_connective": r"그러나|하지만|반면|그렇지만|그런데",
}
POS = r"좋|재밌|재미있|훌륭|감동|최고|추천|웃기|멋지"
NEG = r"별로|지루|최악|실망|나쁘|재미없|형편없|최저|노잼"
NEG_KEYS = ("short_an", "long_ji_anh", "inability_mot", "lexical_negation")
CON_KEYS = ("contrast_jiman", "contrast_neunde", "contrast_connective")
CONDITIONS = ("C0_raw", "C1_new_clean")
SEEDS = (0, 1, 2)
COLORS = {"C0_raw": "#24577A", "C1_new_clean": "#B35C37"}


def setup_style():
    plt.style.use(["science", "no-latex"])
    sns.set_palette([COLORS[c] for c in CONDITIONS])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
                         "axes.titlesize": 11, "figure.dpi": 140, "savefig.dpi": 300,
                         "axes.spines.top": False, "axes.spines.right": False})


def save(fig, stem):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + suffix), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def wilson(correct, n, z=1.9599639845):
    if n == 0:
        return (float("nan"), float("nan"))
    p = correct / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    radius = z * np.sqrt(p * (1-p) / n + z*z / (4*n*n)) / den
    return float(center-radius), float(center+radius)


def load_predictions(folder, test):
    frames = {}
    for condition in CONDITIONS:
        for seed in SEEDS:
            frame = pd.read_csv(folder / f"predictions_{condition}_seed{seed}.csv", dtype={"id": str})
            if len(frame) != len(test) or not frame.id.equals(test.id) or not frame.document.equals(test.document) or not frame.label.equals(test.label):
                raise ValueError(f"Prediction/test alignment failed: {condition}, seed {seed}")
            if frame.p_positive.isna().any() or not frame.p_positive.between(0, 1).all():
                raise ValueError("Invalid prediction probability")
            frames[condition, seed] = frame
    return frames


def make_masks(test):
    text = test.document.fillna("")
    mask = {key: text.str.contains(pattern, regex=True).to_numpy() for key, pattern in PHENOMENA.items()}
    mask["any_negation_marker"] = np.logical_or.reduce([mask[k] for k in NEG_KEYS])
    mask["any_contrast_marker"] = np.logical_or.reduce([mask[k] for k in CON_KEYS])
    neg_count = sum(text.str.count(PHENOMENA[k]).to_numpy() for k in NEG_KEYS)
    mask["multiple_negation_markers"] = neg_count >= 2
    pos_count = text.str.count(POS).to_numpy()
    neg_count_lex = text.str.count(NEG).to_numpy()
    lexical_prediction = np.where(pos_count > neg_count_lex, 1, np.where(neg_count_lex > pos_count, 0, -1))
    mask["lexical_cue_conflicts_gold"] = (lexical_prediction >= 0) & (lexical_prediction != test.label.to_numpy())
    mask["no_negation_or_contrast_marker"] = ~(mask["any_negation_marker"] | mask["any_contrast_marker"])
    return mask, lexical_prediction


def matched_error_difference(frame, marker):
    """Compare marker cases with non-marker cases matched on label and length bin."""
    length_bin = pd.cut(frame.document.str.len(), [-1, 15, 30, 60, 10**9], labels=False).to_numpy()
    strata = list(zip(frame.label.to_numpy(), length_bin))
    marker_error = (~frame.correct.to_numpy())
    target_n = int(marker.sum())
    control_rate = 0.0
    usable = 0
    for key in set(strata):
        in_stratum = np.array([item == key for item in strata])
        a = marker & in_stratum
        b = (~marker) & in_stratum
        if a.sum() and b.sum():
            control_rate += (a.sum() / target_n) * marker_error[b].mean()
            usable += int(a.sum())
    if usable != target_n:
        return {"marker_n": target_n, "matched_n": usable, "marker_error_rate": float(marker_error[marker].mean()),
                "matched_control_error_rate": None, "error_rate_difference": None}
    marker_rate = float(marker_error[marker].mean())
    return {"marker_n": target_n, "matched_n": usable, "marker_error_rate": marker_rate,
            "matched_control_error_rate": float(control_rate), "error_rate_difference": float(marker_rate-control_rate)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figures", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True); args.figures.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(args.test, sep="\t", quoting=csv.QUOTE_NONE, dtype={"id": str}).dropna(subset=["document"]).reset_index(drop=True)
    frames = load_predictions(args.predictions, test)
    masks, lexical_prediction = make_masks(test)
    y = test.label.to_numpy()
    baseline_rows, slice_rows, matched_rows = [], [], []
    for (condition, seed), frame in frames.items():
        pred = frame.prediction.to_numpy()
        correct = pred == y
        confidence = np.where(pred == 1, frame.p_positive.to_numpy(), 1-frame.p_positive.to_numpy())
        cm = confusion_matrix(y, pred, labels=[0, 1])
        precision, recall, _, support = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
        baseline_rows.append({"condition": condition, "seed": seed, "n": len(y),
                              "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
                              "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
                              "precision_negative": precision[0], "recall_negative": recall[0],
                              "precision_positive": precision[1], "recall_positive": recall[1],
                              "mean_confidence_correct": float(confidence[correct].mean()),
                              "mean_confidence_wrong": float(confidence[~correct].mean()),
                              "high_confidence_wrong_n": int(((~correct) & (confidence >= .9)).sum())})
        work = test.copy(); work["correct"] = correct
        for name, marker in masks.items():
            for label in ("all", 0, 1):
                subset = marker if label == "all" else marker & (y == label)
                n = int(subset.sum())
                if n == 0: continue
                k = int(correct[subset].sum())
                low, high = wilson(k, n)
                slice_rows.append({"condition": condition, "seed": seed, "phenomenon": name, "gold_class": label,
                                   "n": n, "correct": k, "accuracy": k/n, "wilson_low": low, "wilson_high": high})
            if name not in ("no_negation_or_contrast_marker",):
                matched_rows.append({"condition": condition, "seed": seed, "phenomenon": name,
                                     **matched_error_difference(work, marker)})
    baseline = pd.DataFrame(baseline_rows); slices = pd.DataFrame(slice_rows); matched = pd.DataFrame(matched_rows)
    baseline.to_csv(args.out / "baseline_metrics.csv", index=False)
    slices.to_csv(args.out / "slice_metrics.csv", index=False)
    matched.to_csv(args.out / "matched_marker_errors.csv", index=False)

    # Automatic tags are only a review queue; syntax and gold-label quality are unverified.
    taxonomy = test[["id", "document", "label"]].copy()
    for name, value in masks.items(): taxonomy[name] = value
    taxonomy["lexical_cue_prediction"] = lexical_prediction
    for seed in SEEDS:
        pred = frames["C0_raw", seed]
        taxonomy[f"prediction_seed{seed}"] = pred.prediction.to_numpy()
        taxonomy[f"p_positive_seed{seed}"] = pred.p_positive.to_numpy()
        taxonomy[f"wrong_seed{seed}"] = pred.prediction.to_numpy() != y
    taxonomy["wrong_seed_count"] = taxonomy[[f"wrong_seed{s}" for s in SEEDS]].sum(axis=1)
    taxonomy = taxonomy[taxonomy.wrong_seed_count > 0].copy()
    tags = []
    for _, row in taxonomy.iterrows():
        item = []
        if row.any_negation_marker: item.append("negation_context_candidate")
        if row.any_contrast_marker: item.append("contrast_context_candidate")
        if row.lexical_cue_conflicts_gold: item.append("lexical_polarity_bias_candidate")
        tags.append(";".join(item or ["other_unresolved"]))
    taxonomy["provisional_tags"] = tags
    taxonomy["taxonomy_status"] = "automatic_provisional"
    taxonomy["gold_review_status"] = "unreviewed"
    taxonomy.to_csv(args.out / "error_taxonomy.csv", index=False)
    review = taxonomy[(taxonomy.wrong_seed_count == 3) & (taxonomy.any_negation_marker | taxonomy.any_contrast_marker)].copy()
    review["mean_model_confidence_wrong"] = np.mean([np.where(review[f"prediction_seed{s}"].eq(1),
                                                             review[f"p_positive_seed{s}"], 1-review[f"p_positive_seed{s}"])
                                                    for s in SEEDS], axis=0)
    review = review.sort_values(["mean_model_confidence_wrong", "id"], ascending=[False, True]).head(120)
    review.to_csv(args.out / "error_review_queue.csv", index=False)
    review_sheet = review[["id", "document", "label", "prediction_seed0", "prediction_seed1", "prediction_seed2",
                           "provisional_tags", "mean_model_confidence_wrong"]].copy()
    review_sheet = review_sheet.rename(columns={"label": "official_label"})
    for column in ("reviewer_label", "negation_type", "negation_scope", "contrast_relation",
                   "lexical_conflict", "ambiguity_or_annotation_noise", "reviewer", "review_notes"):
        review_sheet[column] = ""
    review_sheet["human_review_status"] = "pending"
    review_sheet.to_csv(args.out / "review_sheet_natural_errors.csv", index=False)

    setup_style()
    cm = baseline[baseline.condition.eq("C0_raw")][["tn", "fp", "fn", "tp"]].mean().to_numpy().reshape(2, 2)
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    sns.heatmap(cm / cm.sum(axis=1, keepdims=True), annot=cm.astype(int), fmt="d", cmap="Blues", vmin=0, vmax=1,
                cbar_kws={"label": "Row-normalized fraction"}, ax=ax, linewidths=.5, linecolor="white")
    ax.set_xticklabels(["Negative", "Positive"]); ax.set_yticklabels(["Negative", "Positive"], rotation=0)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Gold class"); ax.set_title("C0 confusion matrix · mean count over 3 seeds")
    save(fig, args.figures / "baseline_confusion")

    chosen = ["short_an", "long_ji_anh", "inability_mot", "lexical_negation", "contrast_jiman", "contrast_neunde", "contrast_connective"]
    fig, ax = plt.subplots(figsize=(8.3, 3.6))
    subset = slices[slices.phenomenon.isin(chosen) & slices.gold_class.eq("all")]
    for i, name in enumerate(chosen):
        for j, condition in enumerate(CONDITIONS):
            vals = subset[subset.phenomenon.eq(name) & subset.condition.eq(condition)].accuracy.to_numpy()*100
            x = i + (j-.5)*.22
            ax.errorbar(x, vals.mean(), yerr=vals.std(ddof=1), fmt="o", capsize=3,
                        color=COLORS[condition], label=condition if i == 0 else None)
    ax.set_xticks(range(len(chosen)), ["Short an", "Long ji-anh", "Inability mot", "Lexical neg.",
                                       "-jiman", "-neunde", "Connective"], rotation=15, ha="right")
    ax.set_ylabel("Accuracy (%)"); ax.set_title("Natural NSMC marker slices · mean ± seed SD")
    ax.tick_params(top=False, right=False)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.25))
    ax.grid(axis="y", alpha=.25)
    save(fig, args.figures / "marker_accuracy")

    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    for condition in CONDITIONS:
        correct, counts = [], []
        for seed in SEEDS:
            frame = frames[condition, seed]
            p = np.where(frame.prediction.to_numpy() == 1, frame.p_positive.to_numpy(), 1-frame.p_positive.to_numpy())
            c = frame.prediction.to_numpy() == y
            group = pd.DataFrame({"confidence": p, "correct": c, "bin": np.minimum((p*10).astype(int), 9)})
            g = group.groupby("bin").agg(confidence=("confidence", "mean"), accuracy=("correct", "mean"), n=("correct", "size"))
            correct.append(g.accuracy.to_numpy()); counts.append(g.confidence.to_numpy())
        ax.plot(np.mean(counts, axis=0), np.mean(correct, axis=0), marker="o", label=condition, color=COLORS[condition])
    ax.plot([.5, 1], [.5, 1], linestyle="--", color="#777", linewidth=1, label="Perfect calibration")
    ax.set_xlim(.48, 1.01); ax.set_ylim(.48, 1.01)
    ax.set_xlabel("Mean predicted confidence"); ax.set_ylabel("Empirical accuracy")
    ax.set_title("Test confidence calibration"); ax.legend(frameon=False, fontsize=8)
    save(fig, args.figures / "confidence_calibration")

    summary = {"test_n": len(test), "conditions": list(CONDITIONS), "seeds": list(SEEDS),
               "marker_definitions": PHENOMENA, "lexical_positive_regex": POS, "lexical_negative_regex": NEG,
               "taxonomy_status": "automatic_provisional", "review_queue_n": len(review),
               "all_seed_wrong_negation_or_contrast_n": int(((taxonomy.wrong_seed_count == 3) & (taxonomy.any_negation_marker | taxonomy.any_contrast_marker)).sum())}
    (args.out / "failure_discovery_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    report = ["# Negation and contrast failure discovery", "",
              "C0 and C1 checkpoints were freshly trained in this independent repository and evaluated on the official NSMC test. Model selection used validation only.",
              "", "## C0 baseline", "",
              "| Seed | Accuracy | Macro-F1 | TN | FP | FN | TP | Negative precision/recall | Positive precision/recall | Wrong with confidence ≥ .9 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, row in baseline[baseline.condition.eq("C0_raw")].iterrows():
        report.append(f"| {int(row.seed)} | {row.accuracy*100:.2f}% | {row.macro_f1*100:.2f}% | {int(row.tn):,} | {int(row.fp):,} | {int(row.fn):,} | {int(row.tp):,} | {row.precision_negative:.3f}/{row.recall_negative:.3f} | {row.precision_positive:.3f}/{row.recall_positive:.3f} | {int(row.high_confidence_wrong_n):,} |")
    report += ["", "## Natural marker slices", "",
               "Marker rules detect text patterns, not verified negation scope, discourse function, or gold-label validity.", "",
               "| Marker | Test n | C0 accuracy mean ± seed SD | C1 accuracy mean ± seed SD | C0 error-rate difference vs class/length matched non-marker |",
               "|---|---:|---:|---:|---:|"]
    for name in chosen + ["multiple_negation_markers", "lexical_cue_conflicts_gold"]:
        a = slices[slices.phenomenon.eq(name) & slices.gold_class.eq("all")]
        b = matched[matched.phenomenon.eq(name) & matched.condition.eq("C0_raw")]
        n = int(a.n.iloc[0]); c0 = a[a.condition.eq("C0_raw")].accuracy; c1 = a[a.condition.eq("C1_new_clean")].accuracy
        delta = b.error_rate_difference.mean() if b.error_rate_difference.notna().any() else float("nan")
        report.append(f"| {name} | {n:,} | {c0.mean()*100:.2f} ± {c0.std(ddof=1)*100:.2f}% | {c1.mean()*100:.2f} ± {c1.std(ddof=1)*100:.2f}% | {delta*100:+.2f} pp |")
    report += ["", "## Review queue and interpretation", "",
               f"- {summary['all_seed_wrong_negation_or_contrast_n']:,} marker-containing rows were wrong in all three C0 seeds. Top {len(review)} high-confidence cases are in `results/error_review_queue.csv` with IDs and text; this is a review queue, not a prevalence estimate.",
               "- `results/error_taxonomy.csv` assigns only provisional text-pattern tags. Negation scope failure, contrast integration failure, semantic ambiguity, and annotation noise are not inferred automatically.",
               "- Differences between marker and class/length matched non-marker errors are descriptive. Lexical cue lists are small and hand chosen; they cannot validate a shortcut mechanism.",
               "- The 80 synthetic candidate pairs are not independently adjudicated; 60 were marked ambiguous in the first review. Gate 1 requires manual review of natural errors before declaring systematic semantic failures.",
               "", "Figures: `baseline_confusion`, `marker_accuracy`, `confidence_calibration` as Matplotlib/SciencePlots PNG, PDF, and SVG."]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(report) + "\n")
    print(args.report, flush=True)


if __name__ == "__main__": main()
