"""One look for every graph in the project."""

import matplotlib.pyplot as plt

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
# Fixed order: the first series is always blue, the second always orange
SERIES = ["#257de0", "#f47230", "#00b894"]


def use_style():
    """Call once at the top of a script, before drawing anything."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10.5,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "savefig.dpi": 200,
    })


def add_title(fig, title, subtitle):
    """Put the finding in bold at the top left, with what is plotted below it."""
    fig.text(0.02, 0.965, title, size=14, weight="bold", va="top")
    fig.text(0.02, 0.905, subtitle, size=10.5, color=MUTED, va="top")
