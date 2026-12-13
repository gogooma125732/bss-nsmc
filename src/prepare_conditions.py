#!/usr/bin/env python3
"""Prepare predeclared raw, cleaned and size-matched NSMC train splits."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.raw, sep="\t", quoting=csv.QUOTE_NONE, dtype={"id": str})
    assert len(frame) == 150000 and frame.id.is_unique
    empty = frame.document.isna() | frame.document.fillna("").str.strip().eq("")
    eligible = frame.loc[~empty].copy().reset_index(drop=True)
    # Fixed group split prevents identical text in train and validation.
    splitter = GroupShuffleSplit(n_splits=1, test_size=.1, random_state=42)
    tr_idx, va_idx = next(splitter.split(eligible, groups=eligible.document))
    raw = eligible.iloc[tr_idx].copy().sort_index().reset_index(drop=True)
    val = eligible.iloc[va_idx].copy().sort_index().reset_index(drop=True)
    assert not (set(raw.document) & set(val.document))
    groups = raw.groupby("document").label.nunique()
    conflict_text = set(groups[groups > 1].index)
    no_conflict = raw[~raw.document.isin(conflict_text)].copy()
    clean = no_conflict.drop_duplicates("document", keep="first").copy()
    # Fixed random subset, stratified to the cleaned label counts.
    sample = pd.concat([
        raw[raw.label.eq(label)].sample(n=int(clean.label.eq(label).sum()), random_state=700 + label)
        for label in (0, 1)
    ]).sort_index().copy()
    conditions = {"C0_raw": raw, "C1_new_clean": clean, "C2_size_matched": sample,
                  "C4_conflict_only": no_conflict, "C4_dedup_only": raw.drop_duplicates("document", keep="first")}
    for name, data in conditions.items():
        data.to_csv(args.out / f"{name}.tsv", sep="\t", index=False)
    val.to_csv(args.out / "validation.tsv", sep="\t", index=False)
    removed = raw[~raw.id.isin(clean.id)].copy()
    removed["reason"] = np.where(removed.document.isin(conflict_text), "conflicting_labels", "exact_duplicate")
    removed.to_csv(args.out / "removed_with_ids.csv", index=False)
    manifest = {
        "split_seed": 42, "split_method": "GroupShuffleSplit by exact document", "empty_rows_excluded_all_conditions": int(empty.sum()),
        "validation_count": len(val), "validation_label_counts": val.label.value_counts().sort_index().to_dict(),
        "conditions": {k: {"count": len(v), "label_counts": v.label.value_counts().sort_index().to_dict(),
                           "id_overlap_with_validation": len(set(v.id) & set(val.id)),
                           "text_overlap_with_validation": len(set(v.document) & set(val.document))} for k, v in conditions.items()},
        "removed_count": len(removed), "removed_reasons": removed.reason.value_counts().to_dict(),
        "C3_raw_retained_redundant_with_C1": True,
        "cleaning_rules": ["remove all conflicting-label exact-text groups", "keep first ID for remaining exact-text duplicate groups"],
        "historical_cleaning_reconstructed": False,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
