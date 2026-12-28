"""How fine must the mesh be before we can trust the drag of our own wing?

Simulates two wings, one plain and one twisted, on finer and finer meshes. If the drag keeps
moving, it is the mesh talking and not the air. Then does it all again with a second way of
working out the flow, which should end up at the same answer.
Needs the Docker image from check_su2.py. Takes about half an hour.
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aero_copilot.plotting import MUTED, SERIES, add_title, use_style
from aero_copilot.wing import ROE, Size, Wing, fly, number_points

WINGS = {"plain": Wing(), "twisted": Wing(twist=(0, -1, -2.5, -4))}
METHODS = {"JST": {}, "Roe": ROE}  # both named after the people who devised them
SCALES = [0.75, 1, 1.25, 1.5]  # cells in each direction, compared with the default mesh
TABLE = Path("results/mesh_check.csv")


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--cores", type=int, default=6)
parser.add_argument("--graph-only", action="store_true", help="redraw from the saved results")
args = parser.parse_args()

if not args.graph_only:
    rows, start = [], {}
    for method, settings in METHODS.items():
        for scale in SCALES:
            size = Size().scaled(scale)
            points = len(number_points(size)[0])
            for name, wing in WINGS.items():
                started = time.perf_counter()
                folder = f"data/su2/mesh_check/{method}_{name}_{scale}"
                # Each mesh starts from the flow on the one before, so the big ones settle sooner
                drag = fly(folder, wing, size, args.cores, start.get((method, name)), settings).drag
                start[method, name] = (folder, size)
                seconds = time.perf_counter() - started
                rows.append({"method": method, "wing": name, "scale": scale, "points": points, "drag": round(drag, 2)})
                print(f"{method} {name:8} {points:>8,} points  drag {drag:6.2f} counts  {seconds:4.0f} seconds")
    TABLE.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLE, index=False)

table = pd.read_csv(TABLE).pivot(index="points", columns=["method", "wing"], values="drag")
saving = pd.DataFrame({method: table[method]["plain"] - table[method]["twisted"] for method in METHODS})
print("\nDrag in counts of 0.0001")
print(table.round(1).to_string())
print("\nDrag saved by the twist")
print(saving.round(1).to_string())

use_style()
fig, axes = plt.subplots(1, 2, figsize=(9.5, 5))
fig.subplots_adjust(left=0.07, right=0.97, top=0.74, bottom=0.12, wspace=0.18)
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(table.index, [f"{n / 1000:.0f}k" for n in table.index])
    ax.minorticks_off()
    ax.set_xlim(table.index.min() / 1.3, table.index.max() * 1.3)
    ax.set_xlabel("Points in the mesh")
for method, colour in zip(METHODS, SERIES):
    style = {"color": colour, "lw": 2, "marker": "o", "ms": 8, "mec": "white"}
    axes[0].plot(table.index, table[method]["plain"], label=f"{method} method", **style)
    axes[1].plot(saving.index, saving[method], **style)
axes[0].set_ylim(150, 190)
axes[0].set_title("Drag of the plain wing, in counts of 0.0001", size=10.5, color=MUTED, loc="left")
axes[1].set_ylim(0, 10)
axes[1].set_title("Drag saved by twisting it, in counts", size=10.5, color=MUTED, loc="left")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.87), ncol=2, columnspacing=1.4)
add_title(fig, "The drag still moves a little with the mesh, but the saving hardly does",
          "Two ways of solving the flow are closing in on the same drag from opposite sides.")
fig.savefig("figures/mesh_check.png")
print("\nSaved figures/mesh_check.png")
