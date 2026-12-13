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
    lines = ["# 행동 평가", "", f"공식 NSMC test {n_test:,}건 사용. 검증 macro-F1로 체크포인트 선택. 시드 0·1·2 사용. 학습 텍스트와 정확히 같은 test 행 {n_overlap:,}건; 부정 표지 {n_negation:,}건; 대조 표지 {n_contrast:,}건.",
             "", "| 조건 | Test 정확도 평균 ± 시드 SD | Macro-F1 평균 ± SD | 중복 텍스트 제외 정확도 | 부정 표지 정확도 | 대조 표지 정확도 |",
             "|---|---:|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        def fmt(k):
            x = summary[c][k]
            return f"{x['mean']*100:.2f} ± {x['sd']*100:.2f}%"
        lines.append(f"| {c} | {fmt('test_accuracy')} | {fmt('test_macro_f1')} | {fmt('nonoverlap_accuracy')} | {fmt('negation_accuracy')} | {fmt('contrast_accuracy')} |")
    lines.extend(["", "## 쌍체 비교", ""])
    for c in ("C0_raw", "C2_size_matched"):
        x = paired[c]
        deltas = ", ".join(f"{v*100:+.2f}" for v in x["seed_deltas"])
        lines.append(f"- C1 − {c}: 평균 {x['delta']*100:+.2f} pp; paired test-row bootstrap 95% CI [{x['ci_low']*100:+.2f}, {x['ci_high']*100:+.2f}] pp; 시드별 차이 {deltas} pp.")
    lines.extend(["", "## C0·C1 오류 전이", "", "| 시드 | C1만 정답 | C0만 정답 | 둘 다 정답 | 둘 다 오답 |", "|---:|---:|---:|---:|---:|"])
    for row in transition_rows:
        lines.append(f"| {row['seed']} | {row['clean_only_correct']:,} | {row['raw_only_correct']:,} | {row['both_correct']:,} | {row['both_wrong']:,} |")
    lines.append(f"세 시드 모두에서 C1만 맞힌 문장 {int(cases.clean_consensus_gain.sum()):,}건, C0만 맞힌 문장 {int(cases.raw_consensus_gain.sum()):,}건. 원문·정답·시드별 정오표는 `results/consensus_error_cases.csv`에 보존함. 이 집합은 의미 현상별 인간 검증을 거치지 않았음.")
    lines.extend(["", "## 해석 범위", "", "- C1은 새로 정의한 정확히 같은 텍스트의 중복·상충 레이블 제거 정책임. 과거 정제 실험 재현이 아님.",
                  "- Bootstrap 구간은 주어진 3개 시드에서 test 표본 변동만 반영함. 새 학습 시드로의 일반화 불확실성은 충분히 추정하지 못함.",
                  "- 부정·대조 부분집합은 정규식 표지 기반이며 의미론적 정답 검증을 거치지 않음.",
                  "- 별도 진단쌍은 인간 검증 전 provisional 상태여서 정량 지표에서 제외함.",
                  "- 그래프는 이 스크립트가 Matplotlib/SciencePlots로 생성함: `figures/test_performance`, `figures/paired_accuracy_difference`, `figures/validation_trajectory`의 PNG/PDF/SVG."])
    args.out.write_text("\n".join(lines) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
