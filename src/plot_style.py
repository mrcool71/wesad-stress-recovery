"""Shared matplotlib style for Month-3 / thesis figures (print, light surface)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#c98500"
INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3de", "#9a9890"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#86b6ef", "#2a78d6", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#efeeea", "#eb6834"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.8,
})


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[fig] {path}")


def hbar(ax, labels, values, colors=None, fmt="{:.0f}", err=None):
    """Horizontal bars, first label on top, each bar direct-labelled."""
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values, color=colors or BLUE, height=0.62, xerr=err,
            error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    span = max(values) or 1
    errs = err if err is not None else [0] * len(values)
    for yi, v, e in zip(y, values, errs):
        ax.text(v + e + span * 0.015, yi, fmt.format(v), va="center", fontsize=9, color=INK)
