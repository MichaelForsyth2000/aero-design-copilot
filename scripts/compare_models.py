"""Draw the 3D network against the best simple model on all four tests."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aero_copilot.plotting import GRID, MUTED, add_title, use_style

NAMES = {"Smooth curve": "Best simple model", "3D network": "3D network"}

if not Path("results/network.csv").exists():
    raise SystemExit("No network results yet. Run scripts/train_network.py first.")
results = pd.concat(pd.read_csv(f"results/{name}.csv") for name in ["simple_models", "network"])
errors = results.pivot(index=["predicts", "test"], columns="model", values="typical_error")
errors = errors[list(NAMES)].dropna()
order = ["Random cars", "Unusual shapes", "Lowest-drag cars", "Highest-drag cars"]

use_style()
fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
fig.subplots_adjust(left=0.17, right=0.97, top=0.76, bottom=0.13, wspace=0.12)
for ax, (target, label) in zip(axes, {"cd": "drag", "cl": "lift"}.items()):
    table = errors.loc[target].reindex([test for test in order if test in errors.loc[target].index])
    rows = range(len(table))[::-1]
    ax.hlines(rows, table.min(axis=1), table.max(axis=1), color=GRID, lw=3, zorder=1)
    for (model, name), shift in zip(NAMES.items(), [0.07, -0.07]):
        # The dots sit slightly apart so that two close results both show
        ax.scatter(table[model], [row + shift for row in rows], s=90, edgecolor="white", linewidth=1.5, label=name, zorder=2)
    for row, (_, pair) in zip(rows, table.iterrows()):
        # Each number sits on the outer side of its dot, so the two never overlap
        first = pair.idxmin()
        for model, value in pair.items():
            side = -1 if model == first else 1
            ax.annotate(f"{value:#.2g}", (value, row), (10 * side, 0), textcoords="offset points",
                        ha="right" if side < 0 else "left", va="center", color=MUTED, size=9.5)
    widest = table.to_numpy().max()
    ax.set(xlim=(-0.12 * widest, 1.22 * widest), ylim=(-0.6, len(table) - 0.4),
           xlabel=f"Typical error in {label} coefficient")
    ax.set_yticks(list(rows), table.index)
    ax.grid(axis="y", visible=False)
axes[0].legend(loc="lower left", bbox_to_anchor=(-0.03, 1.0), ncol=2, handletextpad=0.2,
               columnspacing=1.4, borderaxespad=0.1)

add_title(fig, "The 3D network keeps up on ordinary cars but not on extreme ones",
          "Tested on cars neither model had seen. Further left is better.")
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/network_vs_simple.png")
print(errors.round(4).to_string())
print("Saved figures/network_vs_simple.png")
