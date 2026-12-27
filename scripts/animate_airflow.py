"""Draw smoke flowing past the lowest-drag and highest-drag cars, as a looping GIF and a picture."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from PIL import Image

from aero_copilot.airflow import X, Z, follow, load_airflow
from aero_copilot.cars import load_cars
from aero_copilot.plotting import SERIES, add_title, use_style
from aero_copilot.shape import SIZES, CarShape, build_mesh

FRAMES = 50  # one loop; each streak of smoke lives this long
PER_SECOND = 20
TAIL = 7  # how many frames long each streak is
STREAKS = 650
SMOKE = "#10243f"
SLOW_TO_FAST = LinearSegmentedColormap.from_list("air", [SERIES[0], "#a9cbf3", "#f7fafd"])
SLOW_TO_FAST.set_bad(SERIES[0])  # the thin gap touching the car, where the air is still

cars = load_cars().dropna()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cars", nargs="*", type=int, help="car numbers, if you want other ones")
chosen = parser.parse_args().cars or [cars["cd"].idxmin(), cars["cd"].idxmax()]

use_style()
panel, gap, above, below = 2.49, 0.42, 1.25, 0.75  # inches
height = above + len(chosen) * (panel + gap) - gap + below
fig, axes = plt.subplots(len(chosen), 1, figsize=(9, height), squeeze=False)
fig.subplots_adjust(left=0.02, right=0.98, top=1 - above / height, bottom=below / height, hspace=gap / panel)
rng = np.random.default_rng(0)
panels = []
for ax, run in zip(axes.flat, chosen):
    air = load_airflow(run)
    speed = np.hypot(air[..., 0], air[..., 1])
    image = ax.imshow(speed, extent=(X[0], X[-1], Z[0], Z[-1]), origin="lower",
                      cmap=SLOW_TO_FAST, vmin=0, vmax=1, interpolation="bilinear")
    corners, _ = build_mesh(CarShape(*cars.loc[run, SIZES]))
    side = pd.DataFrame(corners[:, [0, 2]], columns=["x", "z"]).groupby("x")["z"]
    ax.fill_between(side.min().index, side.min(), side.max(), color="#3a424c", linewidth=0)
    ax.text(X[0], Z[-1] + 0.025, f"Car {run}, drag {cars.loc[run, 'cd']:.3f}", size=11, weight="bold")
    ax.set(xlim=(X[0], X[-1]), ylim=(Z[0], Z[-1]), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)

    # More streaks start upstream, because the air carries them all to the right
    starts = rng.random((STREAKS, 2)) ** [1.6, 1] * [X[-1] - X[0], Z[-1]] + [X[0], 0]
    # Four small moves per frame keep the paths accurate where the air turns sharply
    path = follow(air, starts, FRAMES * 4, 0.25 / PER_SECOND)[::4]
    streaks = LineCollection([], linewidths=1.2, capstyle="butt")
    ax.add_collection(streaks)
    panels.append((path, rng.integers(0, FRAMES, STREAKS), streaks))

bar = fig.colorbar(image, cax=fig.add_axes((0.36, 0.42 / height, 0.28, 0.11 / height)), orientation="horizontal")
bar.set_ticks([0, 1], labels=["Still air", "Full speed"])
bar.outline.set_visible(False)


def draw(frame):
    """Every streak starts at its own moment in the loop, so the GIF repeats without a jump."""
    for path, starts, streaks in panels:
        age = (frame + starts) % FRAMES
        pieces, shades = [], []
        for back in range(TAIL):
            alive = np.flatnonzero(age - back >= 1)
            ends = path[age[alive] - back, alive], path[age[alive] - back - 1, alive]
            pieces.append(np.stack(ends, axis=1))
            shades.append(np.full(len(alive), 1 - back / TAIL))
        pieces, shades = np.concatenate(pieces), np.concatenate(shades)
        seen = np.isfinite(pieces).all(axis=(1, 2))
        streaks.set_segments(pieces[seen])
        streaks.set_color([to_rgba(SMOKE, 0.75 * shade) for shade in shades[seen]])


add_title(fig, "The highest-drag car pulls the air down behind it" if len(chosen) == 2 else "Air flowing past the car",
          "Average airflow through the middle of each car, from the simulations. Air blows left to right.")
Path("figures").mkdir(exist_ok=True)
draw(0)
fig.savefig("figures/airflow.png", dpi=160)
print("Saved figures/airflow.png")

fig.set_dpi(90)
pictures = []
for frame in range(FRAMES):
    draw(frame)
    fig.canvas.draw()
    picture = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    pictures.append(picture.quantize(160, dither=Image.Dither.NONE))  # keeps the file small
pictures[0].save("figures/airflow.gif", save_all=True, append_images=pictures[1:],
                 duration=1000 // PER_SECOND, loop=0)
print("Saved figures/airflow.gif")
