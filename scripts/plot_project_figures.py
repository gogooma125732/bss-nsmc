"""Render the two method figures from final-report sections 3.5–3.6 and Appendix D."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle


OUT = Path(__file__).resolve().parents[1] / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#111111"
MUTED = "#334155"
RULE = "#cbd5e1"
BLUE = "#315b9f"
TEAL = "#087f83"
OCHRE = "#ac6e30"

try:
    plt.style.use(["science", "no-latex"])
except OSError:
    plt.style.use("default")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "figure.facecolor": "white",
    "svg.fonttype": "path",
})

_cjk_paths = (
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
)
_cjk_path = next((path for path in _cjk_paths if path.is_file()), None)
CJK = FontProperties(fname=str(_cjk_path)) if _cjk_path else FontProperties(family="DejaVu Sans")


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height), dpi=300)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    return fig, ax


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", facecolor="white")
    plt.close(fig)


def arrow(ax, start, end, color=INK, width=1.9, zorder=5):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=16,
        linewidth=width, color=color, zorder=zorder,
        connectionstyle="arc3,rad=0",
    ))


def colored_sentence(fig, ax, x, y, sentence, phrase, accent):
    """Render one exact phrase in color while keeping CJK spacing intact."""
    before, after = sentence.split(phrase, 1)
    for segment, color in ((before, INK), (phrase, accent), (after, INK)):
        artist = ax.text(x, y, segment, color=color, fontsize=16.0,
                         va="center", fontproperties=CJK)
        fig.canvas.draw()
        right = artist.get_window_extent(fig.canvas.get_renderer()).x1
        x = ax.transData.inverted().transform((right, 0))[0]


def backtranslation():
    """Report Appendix D, Case D3: actual four-stage translation text."""
    fig, ax = canvas(15, 6.3)
    rows = [
        (5.42, "KOREAN INPUT", "역대 최고의 애니메이션이라는말이 아깝지 않은명작", True),
        (3.96, "JAPANESE", "「歴代最高のアニメ」という評価にふさわしい名作", True),
        (2.50, "ENGLISH", 'A masterpiece worthy of being called\n"the greatest anime of all time"', False),
        (1.04, "KOREAN OUTPUT", "“역대 최고의 애니메이션”이라 불릴 만한 걸작", True),
    ]
    # The continuous spine makes the order explicit while preserving the report text.
    ax.plot([0.68, 0.68], [1.04, 5.42], color="#9badc3", lw=2.2, zorder=1)
    for index, (y, language, sentence, cjk) in enumerate(rows, start=1):
        if index in (1, 3):
            ax.add_patch(Rectangle((0.20, y - 0.59), 14.6, 1.18,
                                   facecolor="#f1f5fa", edgecolor="none", zorder=0))
        ax.add_patch(Circle((0.68, y), 0.24, facecolor="white",
                            edgecolor=INK, lw=1.7, zorder=3))
        ax.text(0.68, y, str(index), ha="center", va="center", color=INK,
                fontsize=11.8, weight="bold", zorder=4)
        ax.text(1.24, y, language, color=INK, fontsize=14.5,
                weight="bold", va="center")
        ax.plot([3.78, 3.78], [y - 0.43, y + 0.43], color=RULE, lw=1.4)
        if index == 1:
            colored_sentence(fig, ax, 4.13, y, sentence, "아깝지 않은", "#c62828")
        elif index == 4:
            colored_sentence(fig, ax, 4.13, y, sentence, "불릴 만한", "#245ca8")
        else:
            ax.text(4.13, y, sentence, color=INK, fontsize=16.0,
                    va="center", linespacing=1.38,
                    fontproperties=CJK if cjk else None)
        if index < 4:
            next_y = rows[index][0]
            arrow(ax, (0.68, y - 0.37), (0.68, next_y + 0.38),
                  color=INK, width=1.6, zorder=4)
    save(fig, "backtranslation-method")


def paper(ax, x, y, w, h, color, zorder=3):
    """A compact probability sheet with restrained depth cues."""
    dx, dy = 0.11, 0.11
    ax.add_patch(Polygon([(x, y), (x + dx, y + dy),
                          (x + w + dx, y + dy), (x + w, y)],
                         facecolor="#e2e8f0", edgecolor=color,
                         lw=1.1, zorder=zorder))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy),
                          (x + w + dx, y + h + dy), (x + w, y + h)],
                         facecolor="#cbd5e1", edgecolor=color,
                         lw=1.1, zorder=zorder))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white",
                           edgecolor=color, lw=1.6, zorder=zorder + 1))


def pipeline():
    """Fixed-budget conditions and the actual two-level ensemble aggregation."""
    fig, ax = canvas(16, 8.5)

    # Compact, plain specification table; the architecture gets the visual weight.
    ax.text(0.36, 8.12, "TRAINING CONDITIONS", color=INK,
            fontsize=16.0, weight="bold", va="center")
    ax.plot([0.36, 15.64], [7.83, 7.83], color=INK, lw=1.5)
    conditions = [
        (7.47, "Data", "P0 135,025  /  P1 135,208  (+183 reviewed translations)"),
        (7.04, "Objective", "CE  /  R-Drop (mean CE + 4 × symmetric KL)"),
        (6.61, "Backbones", "KLUE-RoBERTa  /  KcELECTRA  /  KoELECTRA"),
        (6.18, "Seeds & budget", "0, 1, 2  /  8,438 optimizer updates per run  /  36 runs total"),
    ]
    for y, key, value in conditions:
        ax.text(0.45, y, key, color=INK, fontsize=12.9,
                weight="bold", va="center")
        ax.text(3.18, y, value, color=INK, fontsize=12.8, va="center")
        ax.plot([0.36, 15.64], [y - 0.23, y - 0.23], color=RULE, lw=0.9)

    ax.text(0.36, 5.57, "INFERENCE ARCHITECTURE", color=INK,
            fontsize=16.0, weight="bold", va="center")
    ax.plot([0.36, 15.64], [5.31, 5.31], color=INK, lw=1.0)
    headers = [
        (0.55, "MODEL"),
        (3.42, "THREE SEEDS"),
        (7.22, "BACKBONE MEAN"),
        (10.61, "WEIGHTED SUM"),
        (13.31, "FINAL OUTPUT"),
    ]
    for x, label in headers:
        ax.text(x, 4.93, label, color=INK, fontsize=11.9,
                weight="bold", va="center")

    rows = [
        (4.11, "KLUE-RoBERTa", BLUE, "1"),
        (2.93, "KcELECTRA", TEAL, "2"),
        (1.75, "KoELECTRA", OCHRE, "3"),
    ]
    for y, model, color, index in rows:
        # Model identity is a colored line, not a large filled box.
        ax.plot([0.55, 0.55], [y - 0.34, y + 0.34], color=color,
                lw=4.5, solid_capstyle="round")
        ax.text(0.77, y + 0.07, model, color=INK, fontsize=13.2,
                weight="bold", va="center")
        ax.text(0.77, y - 0.22, "independent fits", color=MUTED,
                fontsize=10.8, va="center")
        # Each outlined seed is a distinct model prediction, not an empirical value.
        for seed in range(3):
            cx = 3.67 + 0.73 * seed
            ax.add_patch(Circle((cx, y), 0.23, facecolor="white",
                                edgecolor=color, lw=2.1, zorder=3))
            ax.text(cx, y, str(seed), ha="center", va="center",
                    color=INK, fontsize=11.4, weight="bold", zorder=4)
        arrow(ax, (5.42, y), (6.21, y), color=MUTED, width=1.7)
        paper(ax, 6.34, y - 0.34, 2.20, 0.68, color)
        ax.text(7.44, y + 0.08, f"mean p{index}(y | x)",
                color=INK, fontsize=11.6, ha="center", va="center", zorder=6)
        ax.text(7.44, y - 0.18, "over seeds 0, 1, 2", color=MUTED,
                fontsize=10.0, ha="center", va="center", zorder=6)
        ax.plot([8.66, 9.67], [y, y], color=color, lw=2.2,
                solid_capstyle="round", zorder=2)
        ax.text(8.94, y + 0.15, f"w{index}", color=INK,
                fontsize=11.4, weight="bold", ha="center")

    # Independent backbone means meet at one validation-weighted aggregator.
    ax.plot([9.67, 9.67], [1.75, 4.11], color="#64748b", lw=1.8, zorder=2)
    arrow(ax, (9.67, 2.93), (10.26, 2.93), color=MUTED, width=1.9)
    for offset, alpha in ((0.22, 0.28), (0.11, 0.46)):
        ax.add_patch(Circle((10.78 + offset, 2.93 + offset), 0.45,
                            facecolor=TEAL, alpha=alpha, edgecolor="none", zorder=3))
    ax.add_patch(Circle((10.78, 2.93), 0.45, facecolor="white",
                        edgecolor=TEAL, lw=2.3, zorder=5))
    ax.text(10.78, 2.93, "Σ", color=INK, fontsize=21,
            weight="bold", ha="center", va="center", zorder=6)
    ax.text(10.78, 2.12, "weights set on", color=MUTED,
            fontsize=10.7, ha="center")
    ax.text(10.78, 1.85, "validation data", color=MUTED,
            fontsize=10.7, ha="center")
    arrow(ax, (11.27, 2.93), (12.15, 2.93), color=MUTED, width=1.9)

    # The final sheet is a probability vector; no fabricated example values.
    paper(ax, 12.30, 2.17, 3.08, 1.52, TEAL, zorder=5)
    ax.text(12.52, 3.39, "p(y | x)", color=INK, fontsize=15.0,
            weight="bold", va="center", zorder=8)
    ax.plot([12.52, 15.16], [3.20, 3.20], color=RULE, lw=1, zorder=8)
    ax.text(12.52, 2.89, "p(negative | x)", color=INK,
            fontsize=11.6, va="center", zorder=8)
    ax.text(12.52, 2.48, "p(positive | x)", color=INK,
            fontsize=11.6, va="center", zorder=8)

    ax.text(3.99, 0.68, "3 seed predictions per backbone", color=INK,
            fontsize=11.4, ha="center")
    ax.text(10.78, 0.68, "p(y | x) = Σ wᵦ · meanᵦ p(y | x)",
            color=INK, fontsize=11.4, ha="center")
    save(fig, "rdrop-ensemble-method")


if __name__ == "__main__":
    backtranslation()
    pipeline()
