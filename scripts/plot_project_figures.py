"""Generate the project-page method diagrams from the final report (sections 3.5–3.6, appendix D)."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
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


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)


def curved_arrow(ax, a, b, color=MUTED, curve=-0.16, width=2):
    ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={curve}", arrowstyle="-|>",
                                 mutation_scale=18, linewidth=width, color=color, zorder=1))


def backtranslation():
    """Compact top-to-bottom trace using the report's actual Case D3 text."""
    fig, ax = setup(height=6.9)
    black = "#101820"
    rule = "#d4dce8"
    rows = [
        (6.16, "01", "KO · INPUT", "역대 최고의 애니메이션이라는말이 아깝지 않은명작", "KO", BLUE),
        (4.98, "02", "JA · HOP 1", "「歴代最高のアニメ」という評価にふさわしい名作", "JA", BLUE),
        (3.80, "03", "EN · HOP 2", 'A masterpiece worthy of being called\n"the greatest anime of all time"', "EN", BLUE),
        (2.62, "04", "KO · OUTPUT", "“역대 최고의 애니메이션”이라 불릴 만한 걸작", "KO", TEAL),
    ]
    for i, (y, number, label, example, lang, accent) in enumerate(rows):
        ax.add_patch(Rectangle((0.24, y-0.45), 13.50, 0.92,
                               facecolor="#f4f7fb" if i % 2 == 0 else "#ffffff", edgecolor="none"))
        ax.add_patch(Rectangle((0.24, y-0.45), 0.045, 0.92, facecolor=accent, edgecolor="none"))
        ax.text(0.46, y+0.13, number, color=accent, fontsize=10.2, weight="bold", va="center")
        ax.text(1.03, y+0.13, label, color=accent, fontsize=11.1, weight="bold", va="center")
        ax.text(3.45, y+0.13, example, color=black, fontsize=12.0, va="center", linespacing=1.4,
                fontproperties=CJK if lang in ("KO", "JA") else None)
        ax.plot([0.24, 13.74], [y-0.45, y-0.45], color=rule, lw=1)
        if i < 3:
            ax.add_patch(FancyArrowPatch((0.75, y-0.49), (0.75, y-0.70), arrowstyle="-|>",
                                         mutation_scale=11, lw=1.6, color=accent))
    ax.text(0.29, 1.70, "REVIEWED PATCH", color=BLUE, fontsize=10.4, weight="bold")
    ax.plot([2.12, 13.74], [1.78, 1.78], color=rule, lw=1.1)
    stages = ((0.45, "273", "candidates", GOLD), (5.01, "213", "approved", BLUE),
              (9.49, "183", "train additions", TEAL))
    for x, value, label, color in stages:
        ax.text(x, 0.92, value, color=color, fontsize=23, weight="bold", va="center")
        ax.text(x+1.12, 0.92, label, color=black, fontsize=10.6, va="center")
    ax.text(4.18, 0.92, "→", color=MUTED, fontsize=19, va="center")
    ax.text(8.66, 0.92, "→", color=MUTED, fontsize=19, va="center")
    ax.text(0.30, 0.34, "−58 diagnostic-source  ·  −2 label conflicts  ·  −30 validation-source", color=MUTED, fontsize=9.5)
    save(fig, "backtranslation-method.png")


def pipeline():
    """Compact training matrix and inference trace."""
    fig, ax = setup(height=6.4)
    black = "#101820"
    rule = "#d4dce8"
    ax.add_patch(Rectangle((0.24, 3.58), 13.5, 3.12, facecolor="#f4f7fb", edgecolor="none"))
    ax.text(0.46, 6.39, "TRAINING  ·  36 CONDITIONS", color=BLUE, fontsize=11.1, weight="bold")
    ax.plot([0.46, 13.48], [6.18, 6.18], color=rule, lw=1.3)
    for x in (4.60, 9.18):
        ax.plot([x, x], [3.86, 6.06], color=rule, lw=1.2)
    columns = [
        (0.52, "01  DATA", "P0  135,025 reviews", "P1  135,208 reviews", "+183 reviewed Korean returns"),
        (4.88, "02  OBJECTIVE", "CE  or  R-Drop", "R-Drop: two dropout views", "mean CE + 4 × symmetric KL"),
        (9.47, "03  BACKBONES", "KLUE · KcELECTRA · KoELECTRA", "seeds 0, 1, 2 each", "8,438 updates per run"),
    ]
    for x, heading, line1, line2, line3 in columns:
        ax.text(x, 5.78, heading, color=BLUE, fontsize=10.8, weight="bold")
        ax.text(x, 5.17, line1, color=black, fontsize=11.3, weight="bold")
        ax.text(x, 4.57, line2, color=black, fontsize=10.7)
        ax.text(x, 3.97, line3, color=MUTED, fontsize=9.7)
    ax.text(0.46, 3.15, "INFERENCE  ·  PROBABILITY AGGREGATION", color=BLUE, fontsize=11.1, weight="bold")
    ax.plot([0.46, 13.48], [2.94, 2.94], color=rule, lw=1.3)
    for y, color, name in zip((2.48, 2.02, 1.56), (BLUE, TEAL, GOLD), ("KLUE", "KcELECTRA", "KoELECTRA")):
        ax.text(0.48, y, name, va="center", color=color, fontsize=10.2, weight="bold")
        for x in (2.13, 2.43, 2.73):
            ax.add_patch(Circle((x, y), 0.074, facecolor=color, edgecolor="white"))
        ax.plot([2.85, 4.30], [y, y], color=color, lw=1.4)
        ax.text(4.60, y, "mean", ha="center", va="center", color=color, fontsize=10.3, weight="bold")
        curved_arrow(ax, (5.03, y), (8.60, 2.02), color, -0.06, 1.4)
    ax.add_patch(Circle((8.94, 2.02), 0.34, facecolor=TEAL_PALE, edgecolor=TEAL, lw=2))
    ax.text(8.94, 2.02, "Σ", ha="center", va="center", color=TEAL, fontsize=18, weight="bold")
    curved_arrow(ax, (9.34, 2.02), (11.38, 2.02), TEAL, -0.08, 1.8)
    ax.text(11.63, 2.02, "p(y | x)", color=black, va="center", fontsize=13.0, weight="bold")
    ax.text(2.43, 0.98, "3 seed probabilities", ha="center", color=MUTED, fontsize=9.6)
    ax.text(4.60, 0.98, "backbone mean", ha="center", color=MUTED, fontsize=9.6)
    ax.text(8.94, 0.98, "validation-fixed or equal weights", ha="center", color=MUTED, fontsize=9.6)
    ax.text(11.87, 0.98, "ensemble prediction", ha="center", color=MUTED, fontsize=9.6)
    save(fig, "rdrop-ensemble-method.png")


if __name__ == "__main__":
    backtranslation()
    pipeline()
