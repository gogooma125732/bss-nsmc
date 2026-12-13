#!/usr/bin/env python3
"""Audit one human review without promoting it to adjudicated gold labels."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review = pd.read_excel(args.review, dtype=str, keep_default_na=False)
    predictions = pd.read_csv(args.predictions)
    required = {"pair_id", "split", "phenomenon", "human_label_text", "human_label_paired",
                "relation_valid", "ambiguity_or_noise", "reviewer"}
    if required - set(review):
        raise ValueError(f"Missing review fields: {required - set(review)}")
    if len(review) != 80 or not review.pair_id.is_unique:
        raise ValueError("Expected 80 distinct reviewed pairs")
    for column, values in (("human_label_text", {"0", "1"}),
                           ("human_label_paired", {"0", "1"}),
                           ("relation_valid", {"yes", "no"}),
                           ("ambiguity_or_noise", {"yes", "no"})):
        bad = review.loc[~review[column].isin(values), "pair_id"].tolist()
        if bad:
            raise ValueError(f"Invalid or missing {column}: {bad}")
    if not set(predictions.pair_id).issubset(set(review.pair_id)):
        raise ValueError("Prediction IDs are absent from review")
    review["single_reviewer_clear"] = review.relation_valid.eq("yes") & review.ambiguity_or_noise.eq("no")
    args.out.mkdir(parents=True, exist_ok=True)
    review.to_csv(args.out / "first_review_audit.csv", index=False, encoding="utf-8-sig")

    dev = review.loc[review.split.eq("pilot_dev") & review.single_reviewer_clear,
                     ["pair_id", "phenomenon", "human_label_text", "human_label_paired"]]
    merged = predictions.merge(dev, on=["pair_id", "phenomenon"], how="inner", validate="many_to_one")
    merged["original_correct"] = merged.original_prediction.astype(int).eq(merged.human_label_text.astype(int))
    merged["paired_correct"] = merged.paired_prediction.astype(int).eq(merged.human_label_paired.astype(int))
    merged["pair_correct"] = merged.original_correct & merged.paired_correct
    metrics = merged.groupby(["condition", "seed", "phenomenon"], as_index=False).agg(
        n=("pair_id", "nunique"), original_accuracy=("original_correct", "mean"),
        paired_accuracy=("paired_correct", "mean"), pair_accuracy=("pair_correct", "mean"),
        flip_rate=("prediction_flip", "mean"))
    metrics.to_csv(args.out / "first_review_dev_descriptive.csv", index=False)
    counts = review.groupby(["split", "phenomenon", "ambiguity_or_noise"]).size().rename("n").reset_index()
    counts.to_csv(args.out / "first_review_counts.csv", index=False)
    summary = {
        "reviewed_rows": len(review),
        "reviewer_field_filled": int(review.reviewer.ne("").sum()),
        "relation_valid_yes": int(review.relation_valid.eq("yes").sum()),
        "ambiguity_yes": int(review.ambiguity_or_noise.eq("yes").sum()),
        "single_reviewer_clear_total": int(review.single_reviewer_clear.sum()),
        "single_reviewer_clear_dev": len(dev),
        "independent_reviewer_count_verified": 0,
        "adjudicated_gold_count": 0,
        "reserved_final_scored": False,
    }
    (args.out / "first_review_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
