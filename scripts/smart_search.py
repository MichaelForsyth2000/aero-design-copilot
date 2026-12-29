"""Find a low-drag wing with fewer simulations, by letting the model choose each one.

optimise_wing.py chose 40 wings before simulating any. Here the model starts from a few,
picks the most promising wing, sees how it really does, and learns from that before picking the
next. One lucky run proves nothing, so it does it all from several different starts.
Needs the Docker image from check_su2.py. If it is stopped, it carries on when run again.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aero_copilot.export import save_wing
from aero_copilot.plotting import INK, MUTED, SERIES, add_title, use_style
from aero_copilot.wing import ROE, Flight, Size, Wing, fly
from aero_copilot.wing_search import NAMES, allowed, spread_out, to_wing, worth_trying

QUICK = Size().scaled(0.75)
RUNS = Path("data/su2/smart_search")
TRIED = Path("results/smart_search.csv")
CHECKED = Path("results/smart_search_wing.csv")
# A finer mesh for the final check, and a second way of solving the flow
CHECKS = {"176k points": None, "176k points, Roe": ROE}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--cores", type=int, default=6)
parser.add_argument("--starts", type=int, default=3, help="how many times to repeat the search")
parser.add_argument("--first", type=int, default=8, help="wings simulated before the model takes over")
parser.add_argument("--wings", type=int, default=25, help="wings in each search, with the first ones")
args = parser.parse_args()

plain = fly(RUNS / "plain", Wing(), QUICK, args.cores)
start = (RUNS / "plain", QUICK)
rows = pd.read_csv(TRIED).to_dict("records") if TRIED.exists() else []
for search in range(1, args.starts + 1):
    first = spread_out(args.first, seed=search)
    for number in range(1, args.wings + 1):
        if any(row["search"] == search and row["number"] == number for row in rows):
            continue
        if number <= args.first:
            design = first.iloc[number - 1]
        else:
            seen = pd.DataFrame([row for row in rows if row["search"] == search]).dropna()
            design = worth_trying(seen, plain.lift_centre).iloc[0].round(4)
        try:
            flight = fly(RUNS / "wing", to_wing(design), QUICK, args.cores, start)
        except RuntimeError as problem:
            if "did not settle" not in str(problem):
                raise
            flight = Flight(np.nan, np.nan)
        rows.append({"search": search, "number": number} | design.to_dict() | flight._asdict())
        pd.DataFrame(rows).round(4).to_csv(TRIED, index=False)
        print(f"Search {search}, wing {number} of {args.wings}: drag {flight.drag:.1f} counts")

tried = pd.DataFrame(rows)
batch = pd.read_csv("results/wings.csv")
batch_pick = pd.read_csv("results/optimised_wing.csv").set_index("mesh")


def best_so_far(wings):
    """The lowest drag after each simulation, among wings that keep their lift far enough in."""
    fair = wings["drag"].where(wings["lift_centre"] <= plain.lift_centre)
    return fair.cummin().ffill().to_numpy()


target = batch_pick.loc["75k points", "new_drag"]
print(f"\nThe fixed batch: {best_so_far(batch)[-1]:.1f} after {len(batch)} wings, then {target:.1f} for the pick")
lines = {search: best_so_far(wings) for search, wings in tried.groupby("search")}
for search, line in lines.items():
    ahead = np.flatnonzero(line <= target)
    when = f"level with the pick after {ahead[0] + 1}" if len(ahead) else "never level with the pick"
    print(f"Search {search}: {line[-1]:.1f} after {len(line)} wings, {when}")

best = tried.loc[allowed(tried, plain.lift_centre)["drag"].idxmin()]
better = to_wing(best)
print("\nThe best wing of all:")
print(best.to_frame().T.round(3).to_string(index=False))
found = fly(RUNS / "best", better, QUICK, args.cores, start)
checks = [{"mesh": "75k points", "drag": found.drag, "lift_centre": found.lift_centre}]
for name, method in CHECKS.items():
    print(f"Checking it on {name}")
    flight = fly(RUNS / f"best {name}", better, Size(), args.cores, (RUNS / "best", QUICK), method)
    checks.append({"mesh": name} | flight._asdict())
table = pd.DataFrame(checks)
table["batch_pick_drag"] = batch_pick.loc[table["mesh"], "new_drag"].to_numpy()
table["plain_drag"] = batch_pick.loc[table["mesh"], "plain_drag"].to_numpy()
table["saving_percent"] = 100 * (1 - table["drag"] / table["plain_drag"])
for name in NAMES:
    table[name] = best[name]
table.round(4).to_csv(CHECKED, index=False)
print("\n" + table.iloc[:, :6].round(3).to_string(index=False))

for kind in ["stl", "step"]:
    Path(f"designs/smart_search_wing.{kind}").write_bytes(save_wing(better, kind))

use_style()
fig, ax = plt.subplots(figsize=(8, 5.2))
fig.subplots_adjust(left=0.08, right=0.96, top=0.76, bottom=0.12)
steps = np.arange(1, len(batch) + 1)
ax.step(steps, best_so_far(batch), where="post", color=MUTED, lw=2, label="Fixed batch of 40, chosen in advance")
ax.scatter([len(batch) + 1], [target], s=70, color=MUTED, edgecolor="white", linewidth=1, zorder=3)
ax.annotate("The model's one pick\nafter that batch", (len(batch) + 1, target), (6, -12),
            textcoords="offset points", ha="right", va="top", size=10, color=INK)  # fmt: skip
for search, line in lines.items():
    ax.step(np.arange(1, len(line) + 1), line, where="post", color=SERIES[0], lw=2, alpha=0.8,
            label="Model chooses each wing, from three starts" if search == 1 else None)  # fmt: skip
ax.axvline(args.first + 0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(args.first + 1, 109, "Model takes over", size=10, color=INK, va="top")
ax.set_ylim(70, 110)
ax.set_xlim(0, len(batch) + 3)
ax.set_xlabel("Wings simulated")
fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.885), ncol=2, columnspacing=1.4)
add_title(fig, "Letting the model choose each wing takes fewer simulations",
          "Lowest drag found so far, in counts of 0.0001. Friction is left out.")  # fmt: skip
fig.savefig("figures/smart_search.png")
print("\nSaved figures/smart_search.png and designs/smart_search_wing.stl and .step")
