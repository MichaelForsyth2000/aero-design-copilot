"""Find a wing with less drag: simulate a spread of designs, learn from them, pick a new one.

Then simulate the pick, because a model that hunts for low drag is easily fooled by its own
mistakes. Needs the Docker image from check_su2.py. If it is stopped, it carries on from the
last finished wing when run again.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aero_copilot.export import save_wing
from aero_copilot.plotting import INK, MUTED, SERIES, add_title, use_style
from aero_copilot.su2 import read_wing, slice_wing
from aero_copilot.wing import HALF_SPAN, LIFT, ROE, Flight, Size, Wing, fly
from aero_copilot.wing_search import NAMES, learn, pick, spread_out, to_wing

QUICK = Size().scaled(0.75)  # good enough for comparing wings, as check_mesh.py showed
# Finer meshes for the final check, and a second way of solving the flow
CHECKS = {
    "176k points": (Size(), None),
    "176k points, Roe": (Size(), ROE),
    "339k points": (Size().scaled(1.25), None),
}
RUNS = Path("data/su2/optimise_wing")
TRIED = Path("results/wings.csv")
CHECKED = Path("results/optimised_wing.csv")
STATION = 0.5  # halfway to the tip, for the graph of pressures

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--cores", type=int, default=6)
parser.add_argument("--wings", type=int, default=40, help="how many designs to learn from")
args = parser.parse_args()

print("Simulating the plain wing")
plain = fly(RUNS / "plain", Wing(), QUICK, args.cores)
start = (RUNS / "plain", QUICK)  # every other wing starts from the flow round this one
print(f"  drag {plain.drag:.1f} counts, lift centred {plain.lift_centre:.1%} of the way to the tip")

designs = spread_out(args.wings)
done = pd.read_csv(TRIED) if TRIED.exists() else pd.DataFrame(columns=NAMES)
if not np.allclose(done[NAMES].astype(float), designs[: len(done)]):
    raise SystemExit(f"{TRIED} holds a different batch of wings. Move it away to start again")
rows = done.to_dict("records")
for number in range(len(rows), args.wings):
    try:
        flight = fly(RUNS / "wing", to_wing(designs.loc[number]), QUICK, args.cores, start)
    except RuntimeError as problem:
        if "did not settle" not in str(problem):
            raise
        flight = Flight(np.nan, np.nan)  # some wings have unsteady flow, and get left out
    rows.append(designs.loc[number].to_dict() | flight._asdict())
    pd.DataFrame(rows).round(4).to_csv(TRIED, index=False)
    print(f"Wing {number + 1} of {args.wings}: drag {flight.drag:.1f} counts")

wings = pd.DataFrame(rows).dropna()
drag, lift_centre = learn(wings, "drag"), learn(wings, "lift_centre")
new = pick(drag, lift_centre, plain.lift_centre)
predicted, low, high = (float(value[0]) for value in drag(new))
print("\nThe model's pick:")
print(new.round(3).to_string(index=False))
print(f"Predicted drag {predicted:.1f} counts ({low:.1f} to {high:.1f})")

better = to_wing(new.loc[0])
found = fly(RUNS / "new", better, QUICK, args.cores, start)
checks = [("75k points", plain, found)]
for name, (size, method) in CHECKS.items():
    print(f"Checking both wings on {name}")
    before = fly(RUNS / f"plain {name}", Wing(), size, args.cores, start, method)
    after = fly(RUNS / f"new {name}", better, size, args.cores, (RUNS / "new", QUICK), method)
    checks.append((name, before, after))

# No flat wing this long and this heavy can do better than this, whatever its shape
floor = 1e4 * LIFT**2 / (np.pi * 2 * HALF_SPAN**2 / Wing().area)
table = pd.DataFrame([
    {"mesh": name, "plain_drag": before.drag, "new_drag": after.drag,
     "saving_percent": 100 * (1 - after.drag / before.drag),
     "plain_lift_centre": before.lift_centre, "new_lift_centre": after.lift_centre}
    for name, before, after in checks
])  # fmt: skip
table["predicted"], table["predicted_low"], table["predicted_high"] = predicted, low, high
for name in NAMES:
    table[name] = new.loc[0, name]
table.round(4).to_csv(CHECKED, index=False)
print("\n" + table.iloc[:, :6].round(3).to_string(index=False))
print(f"The model said {predicted:.1f} ({low:.1f} to {high:.1f}). The best wing it had seen: {wings['drag'].min():.1f}")
print(f"In theory a flat wing this long cannot go below {floor:.1f}. JST reads a little low, and Roe a little high")

Path("designs").mkdir(exist_ok=True)
for kind in ["stl", "step"]:
    Path(f"designs/low_drag_wing.{kind}").write_bytes(save_wing(better, kind))

use_style()
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.4), width_ratios=[1, 1.15])
fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.12, wspace=0.2)
tried = wings["drag"].to_numpy()
left.scatter(range(1, len(tried) + 1), tried, s=42, color=MUTED, alpha=0.55, edgecolor="white", linewidth=0.8)
left.axhline(plain.drag, color=SERIES[0], lw=2)
left.text(0.62 * len(tried), plain.drag + 2, "Plain wing", va="bottom", size=10, color=INK)
place = len(tried) + 7
left.plot([place, place], [low, high], color=SERIES[1], lw=6, alpha=0.3, solid_capstyle="round")
left.scatter([place], [found.drag], s=80, color=SERIES[1], edgecolor="white", linewidth=1, zorder=3)
left.text(place, high + 3, "New wing", ha="center", size=10, color=INK)
left.set_ylim(low - 8, max(tried.max(), plain.drag) + 12)
left.set_xlim(0, len(tried) + 12)
left.set_xlabel("Wings in the order they were simulated")
left.set_title("Drag, in counts of 0.0001", size=10.5, color=MUTED, loc="left")

last = list(CHECKS)[-1]
for name, label, colour in [("plain", "Plain wing", SERIES[0]), ("new", "New wing", SERIES[1])]:
    cut = slice_wing(read_wing(RUNS / f"{name} {last}" / "surface_flow.vtu"), STATION * HALF_SPAN)
    for upper in [True, False]:
        side = cut[cut["upper"] == upper]
        right.plot(side["along"], side["pressure"], color=colour, lw=2 if upper else 1.2,
                   label=label if upper else None)  # fmt: skip
right.invert_yaxis()
right.set_xlabel("Front edge to back edge")
right.set_title("Pressure coefficient halfway to the tip, suction upwards", size=10.5, color=MUTED, loc="left")
fig.legend(*right.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.885), ncol=2, columnspacing=1.4)
add_title(fig, "The new wing has half the drag before friction, because the shock has gone",
          "Every wing carries the same lift. The pale bar is the range the model gave for its pick.")  # fmt: skip
fig.savefig("figures/optimised_wing.png")
print("\nSaved figures/optimised_wing.png and designs/low_drag_wing.stl and .step")
