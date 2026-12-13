"""Regenerate the three public result figures from report-derived aggregate data.

The checked-in JSON contains only aggregate estimates. Its source fields identify
the private experiment outputs used to compute them; no review text is published.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "docs/data/figure_metrics.json").read_text())
OUT = ROOT / "docs/assets"
BLUE = "#254f9c"
TEAL = "#087c83"
GOLD = "#b56b2b"
INK = "#14233f"
GRID = "#e2e7ee"

try:
    plt.style.use(["science", "no-latex"])
except OSError:
    plt.style.use("default")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.edgecolor": "#aab6c5", "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def finish(fig, name):
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def style_axis(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#aab6c5")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)


def negation():
    rows = DATA["negation_patch"]["rows"]
    fig, ax = plt.subplots(figsize=(11.7, 4.5))
    y = np.arange(len(rows))
    values = np.array([r["effect_pp"] for r in rows])
    colors = [TEAL if value > 0 else GOLD for value in values]
    ax.axvline(0, color=INK, linewidth=1.3)
    for yi, value, color in zip(y, values, colors):
        ax.plot([0, value], [yi, yi], color=color, linewidth=8, solid_capstyle="round")
        ax.scatter([value], [yi], s=100, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(value + (0.09 if value >= 0 else -0.09), yi, f"{value:+.2f}",
                ha="left" if value >= 0 else "right", va="center", color=INK, fontsize=12, weight="bold")
    ax.set_yticks(y, [r["category"] for r in rows], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(-2.50, 1.45)
    ax.set_xticks([-2, -1, 0, 1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:+g}" if value else "0"))
    style_axis(ax)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.96, bottom=0.13)
    finish(fig, "negation.png")


def sarcasm():
    rows = DATA["sarcasm"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.1), sharex=True)
    for ax, label in zip(axes, ("Negative", "Positive")):
        subset = [r for r in rows if r["original_label"] == label]
        ax.set_title(f"Original {label.lower()} label", loc="left", color=INK,
                     fontsize=14, weight="bold", pad=14)
        for y, group in zip((1, 0), ("Yes", "No")):
            r = next(row for row in subset if row["sarcasm"] == group)
            color = GOLD if group == "Yes" else TEAL
            rate = r["rate"]
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, linewidth=3,
                    solid_capstyle="round")
            for bound in (r["ci_low"], r["ci_high"]):
                ax.plot([bound, bound], [y-0.10, y+0.10], color=color, linewidth=2)
            ax.scatter([rate], [y], s=135, color=color, edgecolor="white", linewidth=1.3, zorder=3)
            ax.text(rate+1.5, y+0.18, f"{rate:.2f}%", color=INK, fontsize=11, weight="bold")
        ax.set_yticks((1, 0), [f"Sarcasm yes  (n={subset[0]['n']})", f"Sarcasm no   (n={subset[1]['n']})"],
                      fontsize=10.5)
        ax.set_xlim(0, 52)
        ax.set_ylim(-0.45, 1.65)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        style_axis(ax)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.80, bottom=0.18, wspace=0.35)
    finish(fig, "sarcasm-label.png")


def patch():
    rows = DATA["official_test_patch"]["rows"]
    models = ["KLUE-RoBERTa", "KcELECTRA", "KoELECTRA"]
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.4), sharey=True)
    for ax, key, title in zip(axes, ("accuracy_pp", "macro_f1_pp"), ("Accuracy", "Macro F1")):
        ax.set_title(title, loc="left", color=INK, fontsize=14, weight="bold", pad=13)
        ax.axvline(0, color=INK, linewidth=1.2)
        for i, model in enumerate(models):
            y = 2-i
            for objective, offset, color in (("CE", 0.13, BLUE), ("R-Drop", -0.13, TEAL)):
                value = next(r[key] for r in rows if r["backbone"] == model and r["objective"] == objective)
                ax.scatter([value], [y+offset], s=110, color=color, edgecolor="white", linewidth=1.2, zorder=3)
                ax.text(value + (0.005 if value < -0.015 else -0.005), y+offset,
                        f"{value:+.2f}" if abs(value) >= 0.005 else "0.00",
                        ha="left" if value < -0.015 else "right", va="center", color=INK, fontsize=9.5)
        ax.set_yticks((2, 1, 0), models, fontsize=11.5)
        ax.set_xlim(-0.15, 0.035)
        ax.set_ylim(-0.55, 2.55)
        ax.set_xticks([-0.15, -0.10, -0.05, 0])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:+.2f}" if value else "0"))
        style_axis(ax)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=9, color=color)
               for color in (BLUE, TEAL)]
    fig.legend(handles, ["CE", "R-Drop"], frameon=False, loc="upper right",
               bbox_to_anchor=(0.98, 0.99), ncol=2, fontsize=10)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.81, bottom=0.17, wspace=0.35)
    finish(fig, "patch.png")


if __name__ == "__main__":
    negation()
    sarcasm()
    patch()
