"""Generate the project-page method diagrams from the final report (sections 3.5–3.6, appendix D)."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.font_manager import FontProperties


OUT = Path(__file__).resolve().parents[1] / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#254f9c"
NAVY = "#14233f"
PALE = "#eaf0fb"
TEAL = "#087c83"
TEAL_PALE = "#e7f5f3"
GOLD = "#b56b2b"
GOLD_PALE = "#fff5ea"
MUTED = "#52647b"

try:
    plt.style.use(["science", "no-latex"])
except OSError:
    plt.style.use("default")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "figure.facecolor": "white"})
_cjk_paths = (
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
)
_cjk_path = next((path for path in _cjk_paths if path.is_file()), None)
CJK = FontProperties(fname=str(_cjk_path)) if _cjk_path else FontProperties(family="DejaVu Sans")


def setup(width=14, height=6.5):
    fig, ax = plt.subplots(figsize=(width, height), dpi=180)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    fig.subplots_adjust(left=0.035, right=0.965, top=0.96, bottom=0.05)
    return fig, ax


def box(ax, x, y, w, h, title, body, color=BLUE, fill=PALE, korean=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.13,rounding_size=0.16",
                                linewidth=1.4, edgecolor=color, facecolor=fill))
    ax.text(x + 0.18, y + h - 0.33, title, color=color, fontsize=12, weight="bold", va="top")
    ax.text(x + 0.18, y + h - 0.88, body, color=NAVY, fontsize=11.2, va="top",
            linespacing=1.3, fontproperties=CJK if korean else None)


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
                                 linewidth=1.7, color=color, shrinkA=5, shrinkB=5))


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)


def round_node(ax, x, y, radius, color, fill, label):
    ax.add_patch(Circle((x, y), radius, facecolor=fill, edgecolor=color, linewidth=2.2, zorder=3))
    ax.text(x, y, label, ha="center", va="center", color=color, fontsize=22, weight="bold", zorder=4)


def curved_arrow(ax, a, b, color=MUTED, curve=-0.16, width=2):
    ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={curve}", arrowstyle="-|>",
                                 mutation_scale=18, linewidth=width, color=color, zorder=1))


def backtranslation():
    fig, ax = setup(height=7.4)
    ax.text(0.1, 6.7, "01  /  TARGETED BACK-TRANSLATION", color=BLUE, fontsize=12, weight="bold")
    ax.text(0.1, 6.3, "From double negation to an audited training paraphrase", color=NAVY, fontsize=19, weight="bold")
    ax.text(0.1, 5.93, "Report Appendix D, Case D3  ·  positive sentiment  ·  DeepL Korean → Japanese → English → Korean", color=MUTED, fontsize=10.6)

    nodes = [(1.65, "KO", BLUE, PALE, "Korean source"),
             (5.2, "JA", BLUE, PALE, "Japanese"),
             (8.75, "EN", BLUE, PALE, "English"),
             (12.3, "KO", TEAL, TEAL_PALE, "Korean return")]
    for x, glyph, color, fill, name in nodes:
        round_node(ax, x, 4.78, 0.49, color, fill, glyph)
        ax.text(x, 4.04, name, ha="center", color=color, fontsize=12, weight="bold")
    for x1, x2 in ((2.2, 4.64), (5.76, 8.19), (9.31, 11.74)):
        curved_arrow(ax, (x1, 4.78), (x2, 4.78), BLUE, -0.22, 2.2)

    examples = ["역대 최고의 애니메이션이라는\n말이 아깝지 않은 명작",
                "「歴代最高のアニメ」という\n評価にふさわしい名作",
                'A masterpiece worthy of being\ncalled "the greatest anime\nof all time"',
                "“역대 최고의 애니메이션”\n이라 불릴 만한 걸작"]
    for i, (x, *_rest) in enumerate(nodes):
        ax.text(x, 3.58, examples[i], ha="center", va="top", color=NAVY, fontsize=10.9,
                linespacing=1.38, fontproperties=CJK if i != 2 else None)

    ax.plot([0.25, 13.75], [2.58, 2.58], color="#dce3ee", lw=1.6)
    ax.text(0.2, 2.28, "PROVENANCE AND LABEL AUDIT", color=BLUE, fontsize=11, weight="bold")
    stages = [(1.6, "273", "candidate pairs", "59 + 214 across two classes", GOLD),
              (6.9, "213", "approved pairs", "58 diagnostic-source + 2 label conflicts removed", BLUE),
              (12.15, "183", "train additions", "30 validation-source pairs held out", TEAL)]
    for x, count, title, subtitle, color in stages:
        ax.text(x, 1.63, count, ha="center", color=color, fontsize=31, weight="bold")
        ax.text(x, 1.19, title, ha="center", color=NAVY, fontsize=12, weight="bold")
        ax.text(x, 0.87, subtitle, ha="center", color=MUTED, fontsize=9.5)
    curved_arrow(ax, (3.46, 1.49), (4.94, 1.49), GOLD, -0.25)
    curved_arrow(ax, (8.83, 1.49), (10.3, 1.49), TEAL, -0.25)
    ax.text(0.2, 0.29, "DeepL translation requests, not a recorded natural-language prompt. Only the reviewed return sentence was added to P1.",
            fontsize=10.1, color=MUTED)
    save(fig, "backtranslation-method.png")


def pipeline():
    fig, ax = setup(height=7.4)
    ax.text(0.1, 6.7, "02  /  R-DROP + ENSEMBLE", color=BLUE, fontsize=12, weight="bold")
    ax.text(0.1, 6.3, "From R-Drop training to ensemble predictions", color=NAVY, fontsize=19, weight="bold")
    ax.text(0.1, 5.93, "3 backbones × P0/P1 × CE/R-Drop × 3 seeds = 36 fixed-budget conditions", color=MUTED, fontsize=10.8)

    # Training track: stacked data sheets, twin dropout views, neural layers, checkpoint disk.
    for dx, dy in ((0.0, 0.0), (0.13, 0.13), (0.26, 0.26)):
        ax.add_patch(Rectangle((0.77+dx, 4.5+dy), 1.12, 0.84, angle=-7,
                               facecolor="white", edgecolor=GOLD, lw=1.7, zorder=3))
        ax.plot([1.02+dx, 1.62+dx], [5.08+dy, 5.08+dy], color=GOLD, lw=1.5, zorder=4)
    for y in (4.75, 5.12):
        ax.add_patch(Circle((5.0, y), 0.23, facecolor=PALE, edgecolor=BLUE, lw=1.8, zorder=3))
        ax.plot([5.34, 5.58], [y, 4.94], color=BLUE, lw=1.7)
    for x, ys in ((8.3, (4.68, 4.94, 5.2)), (8.85, (4.6, 4.8, 5.05, 5.28)), (9.4, (4.75, 5.14))):
        for y in ys:
            ax.add_patch(Circle((x, y), 0.09, facecolor=TEAL, edgecolor="white", zorder=4))
    for x1, x2 in ((8.3, 8.85), (8.85, 9.4)):
        for y1 in (4.75, 5.05, 5.22):
            for y2 in (4.78, 5.12):
                ax.plot([x1, x2], [y1, y2], color="#a5c5c5", lw=0.8, zorder=2)
    ax.add_patch(Circle((12.62, 4.94), 0.49, facecolor=TEAL_PALE, edgecolor=TEAL, lw=2))
    ax.text(12.62, 4.94, "✓", color=TEAL, ha="center", va="center", fontsize=25, weight="bold")
    for start, end in (((2.17, 4.95), (4.55, 4.95)), ((5.63, 4.95), (7.92, 4.95)), ((9.75, 4.95), (12.05, 4.95))):
        curved_arrow(ax, start, end, BLUE, -0.12, 2.2)
    labels = [(1.5, "P0 / P1", "135,025 / 135,208 rows"),
              (5.05, "CE / R-Drop", "R-Drop: 2 passes + α=4 KL"),
              (8.85, "3 backbones × 3 seeds", "KLUE · KcELECTRA · KoELECTRA"),
              (12.62, "Checkpoints", "8,438 updates per condition")]
    for x, title, detail in labels:
        ax.text(x, 4.08, title, ha="center", color=NAVY, fontsize=11.5, weight="bold")
        ax.text(x, 3.74, detail, ha="center", color=MUTED, fontsize=9.5)

    ax.plot([0.25, 13.75], [3.36, 3.36], color="#dce3ee", lw=1.5)
    ax.text(0.2, 3.05, "INFERENCE  /  PROBABILITY AGGREGATION", color=BLUE, fontsize=11, weight="bold")
    # Nine colored seed dots enter three mean nodes, then one weighted aggregation node.
    model_colors = (BLUE, TEAL, GOLD)
    for row, color in enumerate(model_colors):
        y = 2.52 - row * 0.55
        for x in (1.1, 1.45, 1.8):
            ax.add_patch(Circle((x, y), 0.09, facecolor=color, edgecolor="white", zorder=4))
        ax.plot([1.97, 3.55], [y, y], color=color, lw=1.5)
        ax.add_patch(Circle((3.8, y), 0.24, facecolor="white", edgecolor=color, lw=2))
        ax.text(3.8, y, "μ", ha="center", va="center", color=color, fontsize=15, weight="bold")
        curved_arrow(ax, (4.12, y), (8.34, 1.97), color, -0.08, 1.5)
    ax.add_patch(Circle((8.7, 1.97), 0.36, facecolor=TEAL_PALE, edgecolor=TEAL, lw=2.2))
    ax.text(8.7, 1.97, "Σ", ha="center", va="center", color=TEAL, fontsize=19, weight="bold")
    curved_arrow(ax, (9.12, 1.97), (12.06, 1.97), TEAL, -0.1, 2.2)
    ax.add_patch(Circle((12.5, 1.97), 0.38, facecolor=TEAL, edgecolor=TEAL))
    ax.text(12.5, 1.97, "p", ha="center", va="center", color="white", fontsize=20, weight="bold")
    ax.text(1.48, 0.81, "3 seed probabilities\nper backbone", ha="center", color=MUTED, fontsize=10)
    ax.text(4.05, 0.81, "backbone means", ha="center", color=MUTED, fontsize=10)
    ax.text(8.7, 0.81, "equal or validation-fixed weights", ha="center", color=MUTED, fontsize=10)
    ax.text(12.5, 0.81, "ensemble prediction", ha="center", color=MUTED, fontsize=10)
    ax.text(0.2, 0.22, "P0 and P1 are compared separately; official test labels never select checkpoints or ensemble weights.", fontsize=10.1, color=MUTED)
    save(fig, "rdrop-ensemble-method.png")


if __name__ == "__main__":
    backtranslation()
    pipeline()
