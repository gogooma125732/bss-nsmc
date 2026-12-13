#!/usr/bin/env python3
"""Fixed, untuned character TF-IDF baseline on the exact C0 NSMC split."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(args.train, sep="\t", dtype={"id": str})
    test = pd.read_csv(args.test, sep="\t", quoting=csv.QUOTE_NONE, dtype={"id": str}).dropna(subset=["document"]).reset_index(drop=True)
    if train.document.isna().any() or train.id.duplicated().any() or set(train.id) & set(test.id):
        raise ValueError("Invalid split")
    started = time.monotonic()
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=300_000,
                        sublinear_tf=True, dtype=np.float32),
        LogisticRegression(C=1, solver="liblinear", max_iter=500, random_state=42),
    )
    model.fit(train.document, train.label)
    tmp = args.checkpoint.with_suffix(args.checkpoint.suffix + ".tmp")
    joblib.dump(model, tmp, compress=3)
    os.replace(tmp, args.checkpoint)
    probability = model.predict_proba(test.document)[:, 1]
    prediction = (probability >= .5).astype(int)
    cm = confusion_matrix(test.label, prediction, labels=[0, 1])
    precision, recall, _, support = precision_recall_fscore_support(test.label, prediction, labels=[0, 1], zero_division=0)
    result = {"model": "char 2–4 TF-IDF + LogisticRegression", "train_n": len(train), "test_n": len(test),
              "train_source": str(args.train), "max_features": 300000, "min_df": 3, "C": 1,
              "accuracy": float(accuracy_score(test.label, prediction)),
              "macro_f1": float(f1_score(test.label, prediction, average="macro")),
              "confusion_matrix": cm.tolist(), "precision": precision.tolist(), "recall": recall.tolist(),
              "checkpoint": str(args.checkpoint), "elapsed_minutes": (time.monotonic()-started)/60}
    (args.out / "tfidf_baseline.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    output = test[["id", "document", "label"]].copy()
    output["prediction"] = prediction
    output["p_positive"] = probability
    output.to_csv(args.out / "tfidf_test_predictions.csv", index=False)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__": main()
