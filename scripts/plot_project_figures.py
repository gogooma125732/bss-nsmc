"""Generate the project-page method diagrams from the final report (sections 3.5–3.6, appendix D)."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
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
    """Four large, monochrome translation rows from report Appendix D, Case D3."""
    fig, ax = setup(height=5.5)
    ink = "#111111"
    rule = "#d5dbe3"
    rows = [
        (6.05, "01", "KOREAN INPUT", "역대 최고의 애니메이션이라는말이 아깝지 않은명작", True),
        (4.36, "02", "JAPANESE", "「歴代最高のアニメ」という評価にふさわしい名作", True),
        (2.67, "03", "ENGLISH", 'A masterpiece worthy of being called\n"the greatest anime of all time"', False),
        (0.98, "04", "KOREAN OUTPUT", "“역대 최고의 애니메이션”이라 불릴 만한 걸작", True),
    ]
    for i, (y, number, label, sentence, cjk) in enumerate(rows):
        ax.add_patch(Rectangle((0.2, y-0.61), 13.60, 1.27,
                               facecolor="#f6f7f9" if i % 2 == 0 else "white", edgecolor="none"))
        ax.text(0.50, y, number, color=ink, fontsize=13, weight="bold", va="center")
        ax.text(1.12, y, label, color=ink, fontsize=14.5, weight="bold", va="center")
        ax.text(3.8, y, sentence, color=ink, fontsize=16.2, va="center", linespacing=1.4,
                fontproperties=CJK if cjk else None)
        ax.plot([0.2, 13.8], [y-0.61, y-0.61], color=rule, lw=1.1)
        if i < 3:
            ax.add_patch(FancyArrowPatch((0.74, y-0.71), (0.74, y-0.99), arrowstyle="-|>",
                                         mutation_scale=13, lw=1.4, color=ink))
    save(fig, "backtranslation-method.png")


def depth_card(ax, x, y, width, height, color, title, seed_dots=False, z=3):
    """A small isometric probability sheet with a visible side face."""
    dx, dy = 0.16, 0.17
    ax.add_patch(Polygon([(x, y), (x+width, y), (x+width+dx, y+dy), (x+dx, y+dy)],
                         closed=True, facecolor=color, edgecolor="white", linewidth=1.1, zorder=z))
    ax.add_patch(Polygon([(x+width, y), (x+width+dx, y+dy), (x+width+dx, y+height+dy), (x+width, y+height)],
                         closed=True, facecolor="#aeb9c7", edgecolor="white", linewidth=0.8, zorder=z-0.1))
    ax.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor="white", lw=1.1, zorder=z+0.1))
    ax.text(x+0.15, y+height/2, title, color="white", fontsize=11, weight="bold", va="center", zorder=z+1)
    if seed_dots:
        for k in range(3):
            ax.add_patch(Circle((x+width-0.66+k*0.19, y+height/2), 0.055,
                                facecolor="white", edgecolor="none", zorder=z+1))


def pipeline():
    """Plain condition table above a layered, depth-cued inference architecture."""
    fig, ax = setup(height=7.0)
    ink, rule = "#111111", "#cdd3db"
    # A plain two-column specification table: no panels, badges, or decorative fill.
    ax.text(0.34, 6.70, "TRAINING CONDITIONS", color=ink, fontsize=14.5, weight="bold")
    ax.plot([0.34, 13.66], [6.47, 6.47], color=ink, lw=1.4)
    conditions = [
        (6.08, "Data", "P0 135,025  /  P1 135,208  (+183 reviewed translations)"),
        (5.65, "Objective", "Cross-entropy  /  R-Drop (two passes; mean CE + 4 × symmetric KL)"),
        (5.22, "Backbones", "KLUE-RoBERTa  /  KcELECTRA  /  KoELECTRA"),
        (4.79, "Seeds & budget", "0, 1, 2  /  8,438 optimizer updates per run  /  36 runs total"),
    ]
    for y, key, value in conditions:
        ax.text(0.42, y, key, va="center", color=ink, fontsize=13.0, weight="bold")
        ax.text(3.1, y, value, va="center", color=ink, fontsize=12.8)
        ax.plot([0.34, 13.66], [y-0.22, y-0.22], color=rule, lw=0.8)

    ax.text(0.34, 4.30, "INFERENCE ARCHITECTURE", color=ink, fontsize=14.5, weight="bold")
    ax.text(0.34, 4.03, "Seed probabilities → backbone means → weighted ensemble → final class probabilities",
            color="#4f5e72", fontsize=10.6)
    # The source stack represents three independently trained backbones, each with three seeds.
    depth_card(ax, 0.55, 2.62, 3.05, 0.58, "#315b9f", "KLUE-RoBERTa", True, z=3)
    depth_card(ax, 0.77, 1.86, 3.05, 0.58, "#137f86", "KcELECTRA", True, z=4)
    depth_card(ax, 0.99, 1.10, 3.05, 0.58, "#b27639", "KoELECTRA", True, z=5)
    ax.text(2.44, 0.65, "3 seeds / backbone", ha="center", color=ink, fontsize=10.8)

    # Three shallow layers encode the three seed-mean probability vectors.
    for j, (y, color, name) in enumerate(((2.59, "#315b9f", "mean p₁"),
                                         (1.94, "#137f86", "mean p₂"),
                                         (1.29, "#b27639", "mean p₃"))):
        depth_card(ax, 5.05+j*0.10, y, 2.16, 0.49, color, name, False, z=3+j)
    ax.text(6.27, 0.65, "seed mean", ha="center", color=ink, fontsize=10.8)
    curved_arrow(ax, (4.05, 2.0), (4.91, 2.0), "#455369", -0.06, 2.0)

    # Transparent tilted planes and weighted-sum disc give the aggregation real depth.
    for j, y in enumerate((2.43, 2.01, 1.59)):
        ax.add_patch(Polygon([(8.04+j*0.08, y), (9.57+j*0.08, y),
                              (9.78+j*0.08, y+0.20), (8.25+j*0.08, y+0.20)],
                             facecolor=(0.12, 0.52, 0.55, 0.15+j*0.08), edgecolor="#0c7f84", lw=1.2, zorder=4+j))
    ax.add_patch(Circle((8.94, 2.08), 0.31, facecolor="#e0f2ef", edgecolor="#0c7f84", lw=2.0, zorder=8))
    ax.text(8.94, 2.08, "Σ", ha="center", va="center", color="#086d72", fontsize=18, weight="bold", zorder=9)
    ax.text(8.96, 0.65, "validated weights", ha="center", color=ink, fontsize=10.8)
    curved_arrow(ax, (7.44, 2.0), (8.00, 2.0), "#455369", -0.06, 2.0)
    curved_arrow(ax, (9.84, 2.0), (10.65, 2.0), "#455369", -0.06, 2.0)

    # Final two-class probability vector, visibly tilted and raised above its shadow.
    ax.add_patch(Polygon([(10.92, 1.17), (13.24, 1.17), (13.50, 1.43), (11.18, 1.43)],
                         facecolor="#a9c9c7", edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((10.80, 1.34), 2.46, 1.55, facecolor="white", edgecolor="#087c83", lw=1.7, zorder=5))
    ax.text(11.03, 2.53, "p(y | x)", color=ink, fontsize=12.5, weight="bold", zorder=6)
    ax.plot([11.03, 13.04], [2.35, 2.35], color="#cdd3db", lw=0.9, zorder=6)
    ax.text(11.03, 2.12, "p(negative | x)", color=ink, fontsize=10.6, zorder=6)
    ax.text(11.03, 1.74, "p(positive | x)", color=ink, fontsize=10.6, zorder=6)
    ax.text(12.06, 0.65, "ensemble output", ha="center", color=ink, fontsize=10.8)
    save(fig, "rdrop-ensemble-method.png")


if __name__ == "__main__":
    backtranslation()
    pipeline()
