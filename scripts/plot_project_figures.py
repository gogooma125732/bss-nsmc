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


def panel(ax, x, y, w, h, heading, color=BLUE, fill="#f7f9fd"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.11",
                                facecolor=fill, edgecolor="#b9c8db", linewidth=1.2))
    ax.add_patch(Rectangle((x, y+h-0.48), w, 0.48, facecolor=color, edgecolor="none"))
    ax.text(x+0.17, y+h-0.24, heading, color="white", fontsize=11, weight="bold", va="center")


def doc_icon(ax, x, y, color=GOLD):
    for shift in (0, 0.1):
        ax.add_patch(Rectangle((x+shift, y+shift), 0.32, 0.38, facecolor="white", edgecolor=color, lw=1.3))
    for j in (0.18, 0.29):
        ax.plot([x+0.17, x+0.34], [y+j, y+j], color=color, lw=1.1)


def backtranslation():
    """Editorial, top-to-bottom translation trace using the report's D3 text."""
    fig, ax = setup(height=9.2)
    black = "#101820"
    rule = "#d4dce8"
    ax.text(0.24, 6.72, "METHOD 01  /  TARGETED BACK-TRANSLATION", color=BLUE, fontsize=11.5, weight="bold")
    ax.text(0.24, 6.35, "A four-step translation trace", color=NAVY, fontsize=20, weight="bold")
    ax.text(0.24, 6.04, "Actual input and outputs from the final report, Appendix D, Case D3", color=MUTED, fontsize=10.6)

    rows = [
        (5.30, "01", "KOREAN SOURCE", "역대 최고의 애니메이션이라는말이 아깝지 않은명작", "KO", BLUE),
        (4.19, "02", "JAPANESE PIVOT", "「歴代最高のアニメ」という評価にふさわしい名作", "JA", BLUE),
        (3.08, "03", "ENGLISH PIVOT", 'A masterpiece worthy of being called\n"the greatest anime of all time"', "EN", BLUE),
        (1.97, "04", "KOREAN RETURN", "“역대 최고의 애니메이션”이라 불릴 만한 걸작", "KO", TEAL),
    ]
    for i, (y, number, label, example, lang, accent) in enumerate(rows):
        ax.add_patch(Rectangle((0.24, y-0.43), 13.50, 0.89,
                               facecolor="#f4f7fb" if i % 2 == 0 else "#ffffff", edgecolor="none"))
        ax.add_patch(Rectangle((0.24, y-0.43), 0.055, 0.89, facecolor=accent, edgecolor="none"))
        ax.text(0.46, y+0.14, number, color=accent, fontsize=10.2, weight="bold", va="center")
        ax.text(1.02, y+0.14, label, color=accent, fontsize=11.3, weight="bold", va="center")
        ax.text(3.65, y+0.14, example, color=black, fontsize=12.1, va="center", linespacing=1.42,
                fontproperties=CJK if lang in ("KO", "JA") else None)
        ax.plot([0.24, 13.74], [y-0.43, y-0.43], color=rule, lw=1)
        if i < 3:
            ax.add_patch(FancyArrowPatch((0.75, y-0.47), (0.75, y-0.62), arrowstyle="-|>",
                                         mutation_scale=12, lw=1.6, color=accent))

    ax.text(0.28, 1.21, "REVIEWED PATCH", color=BLUE, fontsize=10.5, weight="bold")
    ax.plot([2.22, 13.74], [1.30, 1.30], color=rule, lw=1.2)
    ax.text(0.38, 0.79, "273", color=GOLD, fontsize=23, weight="bold", va="center")
    ax.text(1.47, 0.79, "candidates", color=black, fontsize=10.6, va="center")
    ax.text(4.11, 0.79, "→", color=MUTED, fontsize=19, va="center")
    ax.text(5.01, 0.79, "213", color=BLUE, fontsize=23, weight="bold", va="center")
    ax.text(6.11, 0.79, "approved", color=black, fontsize=10.6, va="center")
    ax.text(8.35, 0.79, "→", color=MUTED, fontsize=19, va="center")
    ax.text(9.25, 0.79, "183", color=TEAL, fontsize=23, weight="bold", va="center")
    ax.text(10.37, 0.79, "train additions", color=black, fontsize=10.6, va="center")
    ax.text(0.28, 0.26, "DeepL translation requests were recorded as a text sequence, not a natural-language prompt. Only reviewed Korean returns entered P1.",
            color=MUTED, fontsize=9.3)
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
