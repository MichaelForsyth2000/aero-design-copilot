"""Check the downloaded cars and draw a low, a middle and a high drag example."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from aero_copilot.cars import POINTS, load_cars, load_points, load_split
from aero_copilot.plotting import MUTED, add_title, use_style

cars = load_cars()
ready = [run for run in cars.index if (POINTS / f"car_{run:03d}.npz").exists()]
if len(ready) < 3:
    raise SystemExit("Fewer than 3 cars found. Run scripts/download_cars.py first.")
cars = cars.loc[ready]

error = np.array([load_points(run)["drag"] for run in ready]) - cars["cd"]
print(f"{len(cars)} cars ready")
print(f"Drag ranges from {cars['cd'].min():.3f} to {cars['cd'].max():.3f}")
print(f"Our drag against the published drag: worst difference {error.abs().max():.4f}")
hidden = set(load_split("low_drag")["test"])
print(f"{len(hidden & set(ready))} of these are in the hidden low-drag test")

use_style()
suction = LinearSegmentedColormap.from_list("suction", ["#0e3d7e", "#257de0", "#dedede"])
order = cars.sort_values("cd").index
examples = [order[0], order[len(order) // 2], order[-1]]
names = ["Lowest drag", "Middle", "Highest drag"]

fig = plt.figure(figsize=(11, 5))
for i, (run, name) in enumerate(zip(examples, names)):
    points = load_points(run)
    x, y, z = points["centre"].T
    # Seen from behind and above, so hide the points that face away from the reader
    seen = points["normal"] @ np.array([0.72, -0.55, 0.42]) > 0
    ax = fig.add_axes([i / 3, 0.16, 1 / 3, 0.58], projection="3d")
    dots = ax.scatter(x[seen], y[seen], z[seen], c=points["pressure"][seen], s=5, lw=0,
                      cmap=suction, vmin=-0.8, vmax=0, depthshade=False)
    ax.set_box_aspect((np.ptp(x), np.ptp(y), np.ptp(z)), zoom=1.2)
    ax.view_init(elev=25, azim=-37)
    ax.set_axis_off()
    fig.text(i / 3 + 0.165, 0.78, f"{name}: {cars.loc[run, 'cd']:.3f}", ha="center", weight="bold")
    fig.text(i / 3 + 0.165, 0.735, f"car {run}, rear slope {cars.loc[run, 'slant_angle']:.0f}°",
             ha="center", color=MUTED)
bar = fig.colorbar(dots, cax=fig.add_axes([0.35, 0.13, 0.3, 0.022]), orientation="horizontal")
bar.outline.set_visible(False)
bar.set_label("Pressure coefficient (darker blue means a stronger pull)")
add_title(fig, "Air pulling back on the rear of the car creates drag",
          "Drag coefficient and surface pressure for three simulated cars, seen from behind")
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/example_cars.png")
print("Saved figures/example_cars.png")
