"""Improve the wing with the adjoint method, and compare it with the AI search.

The adjoint method starts from one wing and works out which way is downhill for every design
number at once. SLSQP, a standard optimiser, uses that to take a step, and repeats until
the drag stops falling. Run optimise_wing.py and smart_search.py first.
If this is stopped, it carries on when run again.
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from aero_copilot.adjoint import drag_slopes
from aero_copilot.plotting import SERIES, add_title, use_style
from aero_copilot.wing import ROE, Size, Wing, fly
from aero_copilot.wing_search import LIMITS, NAMES, spread_out, to_wing

QUICK = Size().scaled(0.75)
RUNS = Path("data/su2/adjoint")
STEPS = Path("results/adjoint.csv")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--cores", type=int, default=6)
parser.add_argument("--steps", type=int, default=8, help="the most steps from each start")
args = parser.parse_args()

low, high = np.array(list(LIMITS.values())).T
plain = fly(RUNS / "plain", Wing(), QUICK, args.cores)
rows = pd.read_csv(STEPS).to_dict("records") if STEPS.exists() else []


def visit(start, shares):
    """The row for one design, simulating it if it is new. shares runs from 0 to 1 over the limits."""
    design = dict(zip(NAMES, (low + shares * (high - low)).round(6)))
    for row in rows:
        if row["start"] == start and all(abs(row[name] - design[name]) < 1e-5 for name in NAMES):
            return row
    began = time.perf_counter()
    flight = fly(RUNS / start, to_wing(design), QUICK, args.cores, (RUNS / "plain", QUICK))
    row = {"start": start} | design | flight._asdict()
    row["flow_core_minutes"] = args.cores * (time.perf_counter() - began) / 60
    rows.append(row)
    save()
    print(f"  drag {flight.drag:.2f} counts, lift centre {flight.lift_centre:.3f}", flush=True)
    return row


def save():
    pd.DataFrame(rows).to_csv(STEPS, index=False, float_format="%.6g")


def slopes(start, shares):
    row = visit(start, shares)
    if np.isnan(row.get("slope_camber", np.nan)):
        design = {name: row[name] for name in NAMES}
        if rows[-1] is not row:  # the flow of a later design is in the folder
            fly(RUNS / start, to_wing(design), QUICK, args.cores, (RUNS / "plain", QUICK))
        began = time.perf_counter()
        found = drag_slopes(RUNS / start, design, QUICK)
        row |= {f"slope_{name}": value for name, value in found.items()}
        row["adjoint_core_minutes"] = 2 * (time.perf_counter() - began) / 60  # two runs, one core each
        save()
    return np.array([row[f"slope_{name}"] for name in NAMES]) * (high - low)


# The plain wing, and two others in case the way down depends on where it begins
STARTS = {"plain wing": pd.Series({name: getattr(Wing(), name, 0.0) for name in NAMES})}
STARTS |= {f"other wing {number + 1}": design for number, design in spread_out(2).iterrows()}
SCALE = 500  # makes the first step about a third of the limits
for start, design in STARTS.items():
    print(f"\nFrom the {start}")
    minimize(
        lambda shares: visit(start, shares)["drag"] / SCALE,
        ((design[NAMES] - low) / (high - low)).to_numpy(float),
        jac=lambda shares: slopes(start, shares) / SCALE,
        method="SLSQP", bounds=[(0, 1)] * len(NAMES),
        options={"maxiter": args.steps, "ftol": 0.1 / SCALE},
    )  # fmt: skip

tried = pd.DataFrame(rows)
search = pd.read_csv("results/smart_search.csv")
minutes = tried["flow_core_minutes"].mean()  # the AI search ran the same kind, and its own thinking takes seconds
limit = plain.lift_centre


def progress(wings, cost):
    """Computing time so far, and the lowest drag so far where the lift is no further out than it was."""
    fair = wings["drag"].where(wings["lift_centre"] <= limit + 0.0005)
    return cost.cumsum().to_numpy(), fair.cummin().ffill().to_numpy()


lines = {}
for start, wings in tried.groupby("start", sort=False):
    # A wing's slopes are worked out after its drag, so their cost counts towards the next wing
    before = wings["adjoint_core_minutes"].shift(fill_value=0).fillna(0)
    lines["Adjoint method", start] = progress(wings, wings["flow_core_minutes"] + before)
for number, wings in search.groupby("search"):
    lines["AI search", f"start {number}"] = progress(wings, pd.Series(minutes, wings.index))

TARGET = 80.0
table = []
for (method, start), (cost, best) in lines.items():
    there = np.flatnonzero(best <= TARGET)
    table.append({"method": method, "start": start, "best_drag": best[-1], "core_minutes": cost[-1],
                  "minutes_to_80": cost[there[0]] if len(there) else np.nan})  # fmt: skip
table = pd.DataFrame(table).round(2)
print(f"\nOne flow simulation takes {minutes:.1f} core-minutes. "
      f"One set of slopes takes {tried['adjoint_core_minutes'].mean():.1f}")  # fmt: skip
print(table.to_string(index=False))

best = tried[tried["lift_centre"] <= limit + 0.0005].nsmallest(1, "drag").iloc[0]
better = to_wing(best)
print("\nThe adjoint method's best wing:")
print(best[["start", *NAMES, "drag", "lift_centre"]].to_frame().T.to_string(index=False))
fly(RUNS / "best", better, QUICK, args.cores, (RUNS / "plain", QUICK))
ai = pd.read_csv("results/smart_search_wing.csv").set_index("mesh")
checks = []
for name, method in {"176k points": None, "176k points, Roe": ROE}.items():
    flight = fly(RUNS / f"best {name}", better, Size(), args.cores, (RUNS / "best", QUICK), method)
    both = {"adjoint_drag": flight.drag, "ai_search_drag": ai.loc[name, "drag"]}
    checks.append({"mesh": name} | both | dict(best[NAMES]))
    print(f"{name}: {flight.drag:.1f} counts. The AI search's best wing: {ai.loc[name, 'drag']:.1f}")
table.to_csv("results/adjoint_comparison.csv", index=False)
pd.DataFrame(checks).to_csv("results/adjoint_wing.csv", index=False, float_format="%.6g")

use_style()
fig, ax = plt.subplots(figsize=(8, 5.2))
fig.subplots_adjust(left=0.08, right=0.96, top=0.76, bottom=0.12)
seen = set()
for (method, _), (cost, drag) in lines.items():
    ax.step(cost, drag, where="post", lw=2, alpha=0.85, color=SERIES[0 if method == "AI search" else 1],
            label=None if method in seen else f"{method}, from three starts")  # fmt: skip
    ax.scatter(cost[-1], drag[-1], s=45, color=SERIES[0 if method == "AI search" else 1],
               edgecolor="white", linewidth=1, zorder=3)  # fmt: skip
    seen.add(method)
ax.set_ylim(76, 100)
ax.set_xlim(0, None)
ax.set_xlabel("Computing time in core-minutes (one core busy for a minute)")
fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.885), ncol=2, columnspacing=1.4)
add_title(fig, "The adjoint method is the more dependable of the two",
          "Lowest drag found so far, in counts of 0.0001. Friction is left out.")  # fmt: skip
fig.savefig("figures/adjoint.png")
print("\nSaved figures/adjoint.png")
