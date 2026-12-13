#!/usr/bin/env python3
"""Promote independently agreed development-pair labels; never use model outputs."""
import argparse
import json
from pathlib import Path

import pandas as pd

REQUIRED = ("pair_id", "human_label_text", "human_label_paired", "relation_valid",
            "ambiguity_or_noise", "reviewer")


def load_review(path, expected_ids):
    frame = pd.read_csv(path, dtype=str).fillna("").set_index("pair_id", verify_integrity=True)
    missing = set(REQUIRED[1:]) - set(frame.columns)
    if missing or set(frame.index) != expected_ids:
        raise ValueError(f"Review file fields/IDs mismatch: {path}; missing={missing}")
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--reviewer-a", type=Path, required=True)
    ap.add_argument("--reviewer-b", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pairs = pd.read_csv(args.pairs, dtype={"pair_id": str})
    ids = set(pairs.pair_id)
    a, b = load_review(args.reviewer_a, ids), load_review(args.reviewer_b, ids)
    if set(a.reviewer) == set(b.reviewer) or not all(a.reviewer) or not all(b.reviewer):
        raise ValueError("Two distinct nonblank reviewers are required")
    status, labels, paired_labels, audit = [], [], [], []
    for _, pair in pairs.iterrows():
        key = pair.pair_id
        ra, rb = a.loc[key], b.loc[key]
        if pair.split == "reserved_final":
            status.append("provisional"); labels.append(pair.label); paired_labels.append(pair.paired_label)
            continue
        answers = [(ra.human_label_text, ra.human_label_paired), (rb.human_label_text, rb.human_label_paired)]
        complete = all(v in ("0", "1") for answer in answers for v in answer)
        complete &= all(v in ("yes", "no") for v in (ra.relation_valid, rb.relation_valid,
                                                           ra.ambiguity_or_noise, rb.ambiguity_or_noise))
        agree = complete and answers[0] == answers[1] and ra.relation_valid == rb.relation_valid and ra.ambiguity_or_noise == rb.ambiguity_or_noise
        if not complete:
            new_status = "pending_review"
        elif not agree:
            new_status = "needs_adjudication"
        elif ra.relation_valid == "yes" and ra.ambiguity_or_noise == "no":
            new_status = "validated"
        else:
            new_status = "excluded_by_review"
        status.append(new_status)
        labels.append(int(ra.human_label_text) if new_status == "validated" else pair.label)
        paired_labels.append(int(ra.human_label_paired) if new_status == "validated" else pair.paired_label)
        audit.append({"pair_id": key, "status": new_status, "reviewer_a": ra.reviewer, "reviewer_b": rb.reviewer,
                      "labels_agree": bool(complete and answers[0] == answers[1]),
                      "relation_agree": bool(complete and ra.relation_valid == rb.relation_valid),
                      "ambiguity_agree": bool(complete and ra.ambiguity_or_noise == rb.ambiguity_or_noise)})
    pairs["validation_status"] = status
    pairs["label"] = labels; pairs["paired_label"] = paired_labels
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists(): raise FileExistsError(args.out)
    pairs.to_csv(args.out, index=False)
    audit_path = args.out.with_name(args.out.stem + "_agreement.csv")
    pd.DataFrame(audit).to_csv(audit_path, index=False)
    counts = pd.Series(status).value_counts().to_dict()
    args.out.with_suffix(".json").write_text(json.dumps({"status_counts": counts,
        "reviewer_a": sorted(set(a.reviewer)), "reviewer_b": sorted(set(b.reviewer)),
        "reserved_final_scored": False, "model_outputs_used": False}, ensure_ascii=False, indent=2))
    print(json.dumps(counts, ensure_ascii=False), flush=True)


if __name__ == "__main__": main()
