#!/usr/bin/env python3
"""Resumable fixed-update KcELECTRA NSMC fine-tuning."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

MODEL = "beomi/KcELECTRA-base"
REVISION = "681201a097b8120e6dd2a2e63a3e13d338736f88"


def atomic_torch(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    frame = pd.read_csv(path, sep="\t", dtype={"id": str})
    if frame.document.isna().any() or frame.id.duplicated().any():
        raise ValueError(f"Invalid source: {path}")
    return frame


def metrics(model, items, labels, collator, batch_size, device):
    model.eval()
    predictions, losses = [], []
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            ids = list(range(start, min(start + batch_size, len(items))))
            batch = collator([items[i] for i in ids])
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
            predictions.extend(logits.argmax(-1).cpu().tolist())
            losses.append(float(torch.nn.functional.cross_entropy(logits.float(), torch.tensor(labels[ids], device=device)).item()) * len(ids))
    return {"n": len(labels), "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro")), "loss": sum(losses) / len(labels)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--max-updates", type=int, default=8212)
    ap.add_argument("--eval-every", type=int, default=4106)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=.01)
    ap.add_argument("--warmup-ratio", type=float, default=.1)
    ap.add_argument("--limit-train", type=int, default=0)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for training")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU required")
    args.out.mkdir(parents=True, exist_ok=True)
    train, val = load(args.train), load(args.validation)
    if args.limit_train:
        train = train.head(args.limit_train).copy()
    if set(train.id) & set(val.id) or set(train.document) & set(val.document):
        raise RuntimeError("Train/validation leakage")
    config = {"model": MODEL, "revision": REVISION, "tokenizer_revision": REVISION, "condition": args.condition,
              "seed": args.seed, "train_sha256": file_sha(args.train), "validation_sha256": file_sha(args.validation),
              "train_rows": len(train), "validation_rows": len(val), "batch_size": args.batch_size,
              "max_length": args.max_length, "max_updates": args.max_updates, "eval_every": args.eval_every,
              "save_every": args.save_every, "learning_rate": args.lr, "weight_decay": args.weight_decay,
              "warmup_ratio": args.warmup_ratio, "limit_train": args.limit_train, "architecture": "AutoModelForSequenceClassification(num_labels=2)",
              "optimizer": "AdamW", "scheduler": "linear warmup then decay", "selection": "validation macro-F1, loss tiebreak"}
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Resume configuration differs")
    atomic_json(config_path, config)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    if not tok.is_fast:
        raise RuntimeError("Expected fast tokenizer")
    train_items = tok(train.document.tolist(), truncation=True, max_length=args.max_length)
    val_items = tok(val.document.tolist(), truncation=True, max_length=args.max_length)
    train_items = [{key: values[i] for key, values in train_items.items()} for i in range(len(train))]
    val_items = [{key: values[i] for key, values in val_items.items()} for i in range(len(val))]
    collator = DataCollatorWithPadding(tok, pad_to_multiple_of=8)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=2).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = int(args.max_updates * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, args.max_updates)
    cycle_batches = len(train) // args.batch_size
    if cycle_batches < 1:
        raise RuntimeError("Training split too small")
    resume = args.out / "resume.pt"
    step, best_f1, best_loss, history = 0, -1.0, float("inf"), []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        step, best_f1, best_loss, history = state["step"], state["best_f1"], state["best_loss"], state["history"]
        torch.set_rng_state(state["torch_rng"]); torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"RESUME {args.condition} seed={args.seed} step={step}", flush=True)
    if (args.out / "finished.json").exists():
        print("ALREADY FINISHED", flush=True); return
    started = time.monotonic()
    order = None; current_cycle = -1
    while step < args.max_updates:
        cycle, batch_no = divmod(step, cycle_batches)
        if cycle != current_cycle:
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed * 1000003 + cycle)).tolist()
            current_cycle = cycle
        indices = order[batch_no * args.batch_size:(batch_no + 1) * args.batch_size]
        batch = collator([train_items[i] for i in indices])
        batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
        labels = torch.tensor(train.label.iloc[indices].to_numpy(), device="cuda")
        model.train(); optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step(); step += 1
        if step == 1 or step % 100 == 0 or step == args.max_updates:
            elapsed = time.monotonic() - started
            print(f"{args.condition} seed={args.seed} step={step}/{args.max_updates} loss={loss.item():.4f} elapsed_min={elapsed/60:.1f}", flush=True)
        if step % args.eval_every == 0 or step == args.max_updates:
            report = metrics(model, val_items, val.label.to_numpy(), collator, args.batch_size * 2, torch.device("cuda"))
            report["step"] = step; history.append(report)
            if report["macro_f1"] > best_f1 or (report["macro_f1"] == best_f1 and report["loss"] < best_loss):
                best_f1, best_loss = report["macro_f1"], report["loss"]
                atomic_torch(args.out / "best_model.pt", {k: v.detach().cpu() for k, v in model.state_dict().items()})
                atomic_json(args.out / "best_validation.json", report)
            atomic_json(args.out / "history.json", history)
            print("VALIDATION " + json.dumps(report), flush=True)
        if step % args.save_every == 0 or step % args.eval_every == 0 or step == args.max_updates:
            atomic_torch(resume, {"step": step, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                  "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                  "best_f1": best_f1, "best_loss": best_loss, "history": history,
                                  "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
    atomic_json(args.out / "finished.json", {"condition": args.condition, "seed": args.seed, "step": step,
                                              "best_validation_macro_f1": best_f1, "elapsed_minutes_this_session": (time.monotonic()-started)/60})
    print("FINISHED", args.condition, args.seed, flush=True)


if __name__ == "__main__":
    main()
