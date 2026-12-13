#!/usr/bin/env python3
"""Evaluate checkpoints on NSMC and provisional/passed semantic pairs."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "beomi/KcELECTRA-base"
REVISION = "681201a097b8120e6dd2a2e63a3e13d338736f88"
PHENOMENA = {"negation_marker": re.compile(r"안\s|못\s|않|없|아니|별로"),
             "contrast_marker": re.compile(r"지만|는데|그러나|하지만|반면|그런데")}


def predict(model, tok, texts, batch_size=64, max_length=128):
    all_logits = []
    for start in range(0, len(texts), batch_size):
        enc = tok(texts[start:start+batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        enc = {key: value.cuda() for key, value in enc.items()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            all_logits.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(all_logits)


def score(y, logits):
    pred = logits.argmax(1)
    return {"n": len(y), "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--raw-train", type=Path, required=True)
    ap.add_argument("--pairs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    cfg = json.loads((args.checkpoint / "config.json").read_text())
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=2).cuda().eval()
    state = torch.load(args.checkpoint / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    test = pd.read_csv(args.test, sep="\t", quoting=csv.QUOTE_NONE, dtype={"id": str}).dropna(subset=["document"]).reset_index(drop=True)
    logits = predict(model, tok, test.document.tolist(), max_length=cfg["max_length"])
    y = test.label.to_numpy()
    results = {"condition": cfg["condition"], "seed": cfg["seed"], "test": score(y, logits), "slices": {}}
    raw_train = pd.read_csv(args.raw_train, sep="\t", dtype={"id": str})
    no_overlap = ~test.document.isin(set(raw_train.document)).to_numpy()
    results["test_without_exact_train_text_overlap"] = score(y[no_overlap], logits[no_overlap])
    results["test_exact_train_text_overlap_rows"] = int((~no_overlap).sum())
    for name, pattern in PHENOMENA.items():
        mask = test.document.str.contains(pattern).to_numpy()
        results["slices"][name] = score(y[mask], logits[mask])
    pred = test[["id", "document", "label"]].copy()
    pred["prediction"] = logits.argmax(1); pred["margin_pos_minus_neg"] = logits[:,1]-logits[:,0]
    pred["p_positive"] = torch.softmax(torch.tensor(logits), dim=1)[:,1].numpy()
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.predictions, index=False)
    if args.pairs and args.pairs.exists():
        pairs = pd.read_csv(args.pairs)
        validated = pairs[pairs.validation_status.eq("validated")].copy()
        results["diagnostic_pair_count_total"] = len(pairs)
        results["diagnostic_pair_count_validated"] = len(validated)
        if len(validated):
            orig = predict(model, tok, validated.original_text.tolist(), max_length=cfg["max_length"])
            cf = predict(model, tok, validated.counterfactual_text.tolist(), max_length=cfg["max_length"])
            po, pc = orig.argmax(1), cf.argmax(1)
            lo, lc = validated.original_label.to_numpy(), validated.counterfactual_label.to_numpy()
            results["diagnostic"] = {
                "original_accuracy": float(np.mean(po == lo)),
                "counterfactual_accuracy": float(np.mean(pc == lc)),
                "pair_accuracy": float(np.mean((po == lo) & (pc == lc))),
                "preserving_consistency": float(np.mean(po[lo == lc] == pc[lo == lc])) if np.any(lo == lc) else None,
                "changing_sensitivity": float(np.mean(po[lo != lc] != pc[lo != lc])) if np.any(lo != lc) else None,
                "mean_margin_change": float(np.mean((cf[:,1]-cf[:,0])-(orig[:,1]-orig[:,0]))),
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
