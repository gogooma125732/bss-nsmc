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
    ax.text(0.28, 0.26, "The report records DeepL translation outputs, with no natural-language prompt documented. Only reviewed Korean returns entered P1.",
            color=MUTED, fontsize=9.3)
    save(fig, "backtranslation-method.png")


def pipeline():
    """Editorial architecture figure with a compact training table and inference trace."""
    fig, ax = setup(height=7.6)
    black = "#101820"
    rule = "#d4dce8"
    ax.text(0.24, 6.72, "METHOD 02  /  R-DROP + ENSEMBLE", color=BLUE, fontsize=11.5, weight="bold")
    ax.text(0.24, 6.35, "Controlled training, then probability aggregation", color=NAVY, fontsize=19.5, weight="bold")
    ax.text(0.24, 6.04, "3 backbones × P0/P1 × CE/R-Drop × 3 seeds = 36 fixed-budget conditions", color=MUTED, fontsize=10.6)

    ax.add_patch(Rectangle((0.24, 3.60), 13.5, 2.16, facecolor="#f4f7fb", edgecolor="none"))
    ax.text(0.46, 5.48, "TRAINING MATRIX", color=BLUE, fontsize=11.1, weight="bold")
    ax.plot([0.46, 13.48], [5.31, 5.31], color=rule, lw=1.3)
    for x in (4.60, 9.18):
        ax.plot([x, x], [3.83, 5.20], color=rule, lw=1.2)
    columns = [
        (0.52, "01  DATA", "P0  135,025 reviews", "P1  135,208 reviews", "+183 reviewed Korean returns"),
        (4.88, "02  OBJECTIVE", "CE  or  R-Drop", "R-Drop: two dropout views", "mean CE + 4 × symmetric KL"),
        (9.47, "03  BACKBONES", "KLUE · KcELECTRA · KoELECTRA", "seeds 0, 1, 2 each", "8,438 optimizer updates per run"),
    ]
    for x, heading, line1, line2, line3 in columns:
        ax.text(x, 4.94, heading, color=BLUE, fontsize=10.7, weight="bold")
        ax.text(x, 4.54, line1, color=black, fontsize=11.3, weight="bold")
        ax.text(x, 4.12, line2, color=black, fontsize=10.6)
        ax.text(x, 3.76, line3, color=MUTED, fontsize=9.6)

    ax.text(0.46, 3.18, "INFERENCE TRACE", color=BLUE, fontsize=11.1, weight="bold")
    ax.plot([0.46, 13.48], [3.01, 3.01], color=rule, lw=1.3)
    colors = (BLUE, TEAL, GOLD)
    ys = (2.56, 2.10, 1.64)
    names = ("KLUE", "KcELECTRA", "KoELECTRA")
    for y, color, name in zip(ys, colors, names):
        ax.text(0.48, y, name, va="center", color=color, fontsize=10.2, weight="bold")
        for x in (2.13, 2.43, 2.73):
            ax.add_patch(Circle((x, y), 0.074, facecolor=color, edgecolor="white"))
        ax.plot([2.85, 4.30], [y, y], color=color, lw=1.4)
        ax.text(4.60, y, "mean", ha="center", va="center", color=color, fontsize=10.3, weight="bold")
        curved_arrow(ax, (5.03, y), (8.60, 2.10), color, -0.06, 1.4)
    ax.add_patch(Circle((8.94, 2.10), 0.34, facecolor=TEAL_PALE, edgecolor=TEAL, lw=2))
    ax.text(8.94, 2.10, "Σ", ha="center", va="center", color=TEAL, fontsize=18, weight="bold")
    curved_arrow(ax, (9.34, 2.10), (11.38, 2.10), TEAL, -0.08, 1.8)
    ax.text(11.63, 2.10, "p(y | x)", color=black, va="center", fontsize=13.0, weight="bold")
    ax.text(2.43, 1.15, "3 seed probabilities", ha="center", color=MUTED, fontsize=9.7)
    ax.text(4.60, 1.15, "per-backbone mean", ha="center", color=MUTED, fontsize=9.7)
    ax.text(8.94, 1.15, "equal or validation-fixed weights", ha="center", color=MUTED, fontsize=9.7)
    ax.text(11.86, 1.15, "ensemble prediction", ha="center", color=MUTED, fontsize=9.7)
    ax.plot([0.46, 13.48], [0.80, 0.80], color=rule, lw=1.0)
    ax.text(0.46, 0.43, "P0 and P1 remain separate comparisons. Official test labels do not select checkpoints or weights.",
            color=MUTED, fontsize=9.6)
    save(fig, "rdrop-ensemble-method.png")


if __name__ == "__main__":
    backtranslation()
    pipeline()
