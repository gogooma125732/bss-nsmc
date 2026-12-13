#!/usr/bin/env python3
"""Exploratory dev-pair inference; gold metrics require human-validated pairs."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
import seaborn as sns
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "beomi/KcELECTRA-base"
REVISION = "681201a097b8120e6dd2a2e63a3e13d338736f88"
CONDITIONS = ("C0_raw", "C1_new_clean")
SEEDS = (0, 1, 2)
COLORS = {"C0_raw": "#24577A", "C1_new_clean": "#B35C37", "TFIDF": "#66874C"}


def predict_transformer(model, tokenizer, texts, batch_size=32, max_length=128):
    output = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start+batch_size], return_tensors="pt", padding=True,
                          truncation=True, max_length=max_length)
        batch = {k: v.cuda() for k, v in batch.items()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(output)


def add_predictions(rows, pairs, condition, seed, logits_original, logits_paired):
    po = logits_original.argmax(axis=1); pp = logits_paired.argmax(axis=1)
    margin_o = logits_original[:, 1]-logits_original[:, 0]
    margin_p = logits_paired[:, 1]-logits_paired[:, 0]
    for i, row in pairs.iterrows():
        rows.append({"pair_id": row.pair_id, "phenomenon": row.phenomenon, "transformation": row.transformation,
                     "condition": condition, "seed": seed, "validation_status": row.validation_status,
                     "expected_relation": row.expected_relation, "original_prediction": int(po[i]),
                     "paired_prediction": int(pp[i]), "prediction_flip": bool(po[i] != pp[i]),
                     "original_margin": float(margin_o[i]), "paired_margin": float(margin_p[i]),
                     "signed_margin_change": float(margin_p[i]-margin_o[i]),
                     "absolute_margin_change": float(abs(margin_p[i]-margin_o[i])),
                     "candidate_label": int(row.label), "candidate_paired_label": int(row.paired_label)})


def save(fig, stem):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("."+suffix), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--tfidf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figures", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    args.out.mkdir(parents=True, exist_ok=True); args.figures.mkdir(parents=True, exist_ok=True)
    all_pairs = pd.read_csv(args.pairs)
    pairs = all_pairs[all_pairs.split.eq("pilot_dev")].reset_index(drop=True)
    if len(pairs) != 40 or not all_pairs[all_pairs.split.eq("reserved_final")].validation_status.eq("provisional").all():
        raise ValueError("Unexpected pilot split or validation status")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    rows = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            checkpoint = args.runs / f"{condition}_seed{seed}"
            config = json.loads((checkpoint / "config.json").read_text())
            if config["revision"] != REVISION or config["tokenizer_revision"] != REVISION:
                raise ValueError("Model/tokenizer revision mismatch")
            model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=2).cuda().eval()
            model.load_state_dict(torch.load(checkpoint / "best_model.pt", map_location="cpu", weights_only=True))
            original = predict_transformer(model, tokenizer, pairs.text.tolist(), max_length=config["max_length"])
            paired_logits = predict_transformer(model, tokenizer, pairs.paired_text.tolist(), max_length=config["max_length"])
            add_predictions(rows, pairs, condition, seed, original, paired_logits)
            del model
            torch.cuda.empty_cache()
            print(f"PREDICTED {condition} seed={seed}", flush=True)
    tfidf = joblib.load(args.tfidf)
    p0 = np.clip(tfidf.predict_proba(pairs.text)[:, 1], 1e-6, 1-1e-6)
    p1 = np.clip(tfidf.predict_proba(pairs.paired_text)[:, 1], 1e-6, 1-1e-6)
    logit0 = np.stack([np.log(1-p0), np.log(p0)], axis=1)
    logit1 = np.stack([np.log(1-p1), np.log(p1)], axis=1)
    add_predictions(rows, pairs, "TFIDF", -1, logit0, logit1)
    detail = pd.DataFrame(rows)
    detail.to_csv(args.out / "pilot_dev_predictions.csv", index=False)
    summary = detail.groupby(["condition", "seed", "phenomenon"]).agg(
        n=("pair_id", "size"), flips=("prediction_flip", "sum"),
        flip_rate=("prediction_flip", "mean"), mean_abs_margin_change=("absolute_margin_change", "mean"),
        mean_signed_margin_change=("signed_margin_change", "mean")).reset_index()
    summary.to_csv(args.out / "pilot_dev_behavior.csv", index=False)
    validated = detail[detail.validation_status.eq("validated")].copy()
    gold_columns = ["condition", "seed", "phenomenon", "n", "item_accuracy", "pair_accuracy",
                    "meaning_preserving_correct_consistency", "meaning_changing_sensitivity"]
    if len(validated):
        gold_rows = []
        for (condition, seed, phenomenon), group in validated.groupby(["condition", "seed", "phenomenon"]):
            correct_o = group.original_prediction.eq(group.candidate_label)
            correct_p = group.paired_prediction.eq(group.candidate_paired_label)
            same_gold = group.candidate_label.eq(group.candidate_paired_label)
            gold_rows.append({"condition": condition, "seed": seed, "phenomenon": phenomenon, "n": len(group),
                              "item_accuracy": float((correct_o.sum()+correct_p.sum())/(2*len(group))),
                              "pair_accuracy": float((correct_o & correct_p).mean()),
                              "meaning_preserving_correct_consistency": float((correct_o & correct_p & group.original_prediction.eq(group.paired_prediction))[same_gold].mean()) if same_gold.any() else np.nan,
                              "meaning_changing_sensitivity": float(group.original_prediction.ne(group.paired_prediction)[~same_gold].mean()) if (~same_gold).any() else np.nan})
        pd.DataFrame(gold_rows, columns=gold_columns).to_csv(args.out / "semantic_diagnostic_metrics.csv", index=False)
    else:
        pd.DataFrame(columns=gold_columns).to_csv(args.out / "semantic_diagnostic_metrics.csv", index=False)

    plt.style.use(["science", "no-latex"])
    sns.set_palette(list(COLORS.values()))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
    phenomena = list(pairs.phenomenon.drop_duplicates())
    labels = {"negation_presence": "Negation\npresence", "negation_scope": "Negation\ntarget swap",
              "contrast_clause_order": "Contrast\nclause order", "contrast_relation": "Additive vs\ncontrastive"}
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    for j, condition in enumerate(("C0_raw", "C1_new_clean", "TFIDF")):
        for i, phenomenon in enumerate(phenomena):
            values = summary[summary.condition.eq(condition) & summary.phenomenon.eq(phenomenon)].flip_rate.to_numpy()*100
            x = i + (j-1)*.22
            if len(values) > 1:
                ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt="o", capsize=3,
                            color=COLORS[condition], label=condition if i == 0 else None)
            else:
                ax.scatter(x, values[0], color=COLORS[condition], label=condition if i == 0 else None)
    ax.set_xticks(range(len(phenomena)), [labels[p] for p in phenomena])
    ax.set_ylabel("Prediction flip rate (%)")
    ax.set_title("Provisional dev pairs · descriptive model behavior")
    ax.set_ylim(-3, 103); ax.grid(axis="y", alpha=.22)
    ax.tick_params(top=False, right=False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.23))
    save(fig, args.figures / "pilot_flip_rates")

    lines = ["# Shortcut-sensitive pilot evaluation", "",
             "The 40 pilot-dev pairs were evaluated on freshly trained C0/C1 KcELECTRA checkpoints (three seeds each) and a separately fitted TF-IDF baseline. The 40 reserved-final pairs were not evaluated.",
             "", "**All pair labels remain provisional. No gold-label accuracy, pair accuracy, or semantic success claim is reported.**",
             "", "| Phenomenon | Dev pairs | C0 flip rate mean ± seed SD | C1 flip rate mean ± seed SD | TF-IDF flip rate |",
             "|---|---:|---:|---:|---:|"]
    for phenomenon in phenomena:
        part = summary[summary.phenomenon.eq(phenomenon)]
        c0 = part[part.condition.eq("C0_raw")].flip_rate
        c1 = part[part.condition.eq("C1_new_clean")].flip_rate
        tf = part[part.condition.eq("TFIDF")].flip_rate.iloc[0]
        lines.append(f"| {phenomenon} | 10 | {c0.mean()*100:.1f} ± {c0.std(ddof=1)*100:.1f}% | {c1.mean()*100:.1f} ± {c1.std(ddof=1)*100:.1f}% | {tf*100:.1f}% |")
    lines += ["", "Flip rate alone has no direction of correctness. Candidate original/paired labels, text, logits, and margins are in `results/pilot_dev_predictions.csv`. Validated-only metric CSV is intentionally empty until independent label review.",
              "", "The template and lexical groups differ between pilot-dev and reserved-final. This pilot is small and synthetic; its behavior cannot establish a natural-language composition failure.",
              "", "Figure `pilot_flip_rates` is generated with Matplotlib and SciencePlots, as PNG/PDF/SVG."]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines)+"\n")
    print(args.report, flush=True)


if __name__ == "__main__": main()
