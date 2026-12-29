"""Compare the time the AI takes with full simulations, counting its training simulations.

It times new wing simulations on this computer, and checks the AI's guesses for the same wings,
made before it saw the answers. The car simulations are far too big to run here, so their time
comes from the paper that published them.
Needs the Docker image from check_su2.py. If it is stopped, it carries on when run again.
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aero_copilot.cars import load_cars
from aero_copilot.cost import error_by_size, pays_off_after, seconds_for
from aero_copilot.own_data import check_table, train
from aero_copilot.plotting import INK, SERIES, add_title, use_style
from aero_copilot.simple_models import MEASUREMENTS
from aero_copilot.wing import Size, Wing, fly
from aero_copilot.wing_search import NAMES, spread_out, to_wing

QUICK = Size().scaled(0.75)  # the mesh every search used
RUNS = Path("data/su2/cost")
TIMED = Path("results/cost_wings.csv")
WINGS = ["results/wings.csv", "results/smart_search.csv", "results/adjoint.csv"]
# AhmedML paper, table 1 (arXiv 2407.20801): the fine mesh took 184 hours on one 96-core computer
CAR_CORE_HOURS = 184 * 96
PRICE = 2.88  # dollars an hour for that computer (hpc6a.48xlarge, Amazon's Ohio list price, Dec 2026)
MANY = 10_000

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--cores", type=int, default=6)
parser.add_argument("--wings", type=int, default=8, help="new wings to simulate and time")
parser.add_argument("--price", type=float, default=PRICE,
                    help="dollars an hour to rent the 96-core computer used for the cars")  # fmt: skip
args = parser.parse_args()

wings, _ = check_table(pd.concat([pd.read_csv(path) for path in WINGS]), NAMES, "drag")
cars, _ = check_table(load_cars(), MEASUREMENTS, "cd")



def tidy(number):
    return f"{number:,.0f}" if number >= 100 else f"{number:.3g}"


# New wings that no model has seen, guessed first and then simulated
new = spread_out(args.wings, seed=16)
guesses, low, high = train(wings, NAMES, "drag")(new)
rows = pd.read_csv(TIMED).to_dict("records") if TIMED.exists() else []
if any(abs(row[name] - new.iloc[place][name]) > 1e-6 for place, row in enumerate(rows[: len(new)])
       for name in NAMES) or len(rows) > len(new):  # fmt: skip
    parser.exit(1, f"{TIMED} holds different wings. Move it away to start again.\n")
if len(rows) < len(new):
    print("Simulating the plain wing first, as a starting point for the others")
    fly(RUNS / "plain", Wing(), QUICK, args.cores)
for place in range(len(rows), len(new)):
    began = time.perf_counter()
    flight = fly(RUNS / "wing", to_wing(new.iloc[place]), QUICK, args.cores, (RUNS / "plain", QUICK))
    seconds = time.perf_counter() - began
    rows.append(new.iloc[place].to_dict() | {
        "simulated": flight.drag, "predicted": guesses[place], "low": low[place],
        "high": high[place], "seconds": seconds, "cores": args.cores,
    })  # fmt: skip
    pd.DataFrame(rows).round(4).to_csv(TIMED, index=False)
    print(f"Wing {place + 1} of {len(new)}: simulated {flight.drag:.1f} counts in {seconds:.0f} s, "
          f"the AI had said {guesses[place]:.1f}")
timed = pd.DataFrame(rows)
misses = (timed["predicted"] - timed["simulated"]).abs()
inside = timed["simulated"].between(timed["low"], timed["high"]).sum()
print(f"On these {len(timed)} wings the AI was typically {misses.mean():.1f} counts off, "
      f"with {inside} inside its range")  # fmt: skip

print("\nTiming the AI...")
wing_hours = (timed["seconds"] * timed["cores"]).median() / 3600
table = []
for name, designs, inputs, target, hours, sizes, draws in [
    ("Wings", wings, NAMES, "drag", wing_hours, [20, 40, 80, 105], 3),
    ("Cars", cars, MEASUREMENTS, "cd", CAR_CORE_HOURS, [50, 100, 200, 390], 1),
]:
    fitting = seconds_for(lambda: train(designs, inputs, target), 3)
    model = train(designs, inputs, target)
    one, lots = designs.iloc[[0]], designs.sample(MANY, replace=True, random_state=0)
    single, batch = seconds_for(lambda: model(one), 20), seconds_for(lambda: model(lots), 3)
    # The AI's times are counted as if it kept every core busy, which is the least kind to it
    machine = args.cores / 3600
    training = len(designs) * hours + fitting * machine
    each = batch / MANY * machine
    errors = error_by_size(designs, inputs, target, sizes, draws)
    limit = 0.05 * designs[target].median()
    enough = next((size for size, error in errors.items() if error <= limit), None)
    # The price is for the cars' own computer, so it says nothing about wings on a laptop
    dollars = hours / 96 * args.price if name == "Cars" else np.nan
    table.append({
        "designs": name, "simulation_core_hours": hours, "training_simulations": len(designs),
        "training_core_hours": training, "fit_seconds": fitting, "one_prediction_seconds": single,
        "each_of_10000_seconds": batch / MANY,
        "pays_off_after": pays_off_after(hours, training, each),
        "simulation_dollars": dollars, "training_dollars": dollars * len(designs),
        "error_limit": limit, "enough_simulations": enough,
    } | {f"size_{place}": size for place, size in enumerate(sizes, 1)}
      | {f"error_{place}": errors[size] for place, size in enumerate(sizes, 1)})  # fmt: skip
    print(f"\n{name}: one simulation takes {tidy(hours)} core-hours")
    print(f"  Training data: {len(designs)} simulations, {tidy(training)} core-hours")
    if name == "Cars":
        print(f"  Renting the computers would cost ${dollars:,.0f} for one and "
              f"${dollars * len(designs):,.0f} for them all")  # fmt: skip
    print(f"  Fitting the model: {fitting:.1f} s. One prediction: {1000 * single:.1f} ms. "
          f"{MANY:,} at once: {batch:.2f} s")  # fmt: skip
    print(f"  It costs less than simulating once you check more than {table[-1]['pays_off_after'] - 1} designs")
    print("  Error by number of training simulations: "
          + ", ".join(f"{size}: {error:.3g}" for size, error in errors.items()))  # fmt: skip
    print(f"  Smallest of these within 5% of a typical result ({limit:.3g}): {enough}")
costs = pd.DataFrame(table).set_index("designs")
Path("results").mkdir(exist_ok=True)
costs.to_csv("results/cost.csv", float_format="%.6g")

adjoint = pd.read_csv("results/adjoint_comparison.csv").groupby("method")["core_minutes"].mean()
print("\nTo find one good wing, in core-minutes: "
      + ", ".join(f"{method} {minutes:.0f}" for method, minutes in adjoint.items()))  # fmt: skip

use_style()
fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.97, top=0.72, bottom=0.12, wspace=0.28)
checked = np.geomspace(1, 1e4, 200)
for ax, (name, row) in zip(axes, costs.iterrows()):
    each = row["each_of_10000_seconds"] * args.cores / 3600
    ax.plot(checked, checked * row["simulation_core_hours"], color=SERIES[0], label="Simulate every design")
    ax.plot(checked, row["training_core_hours"] + checked * each, color=SERIES[1],
            label="AI, with its training simulations")  # fmt: skip
    place = row["pays_off_after"]
    ax.plot(place, row["training_core_hours"], "o", ms=9, color=INK, mec="white", zorder=3)
    ax.annotate(f"Level after {place - 1:,.0f} designs", (place, row["training_core_hours"]), (-8, 9),
                textcoords="offset points", ha="right", color=INK, size=10)  # fmt: skip
    ax.set(xscale="log", yscale="log", xlim=(1, 1e4), xlabel="Designs checked")
    ax.minorticks_off()
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ax.yaxis.set_major_formatter(
        lambda value, _: f"{value / 1e6:,.0f} million" if value >= 1e6 else f"{value:,.10g}")
    ax.set_title(f"{name}: {row['simulation_core_hours']:,.2g} core-hours each"
                 if row["simulation_core_hours"] < 1 else
                 f"{name}: {row['simulation_core_hours']:,.0f} core-hours each",
                 loc="left", size=11, weight="bold")  # fmt: skip
axes[0].set_ylabel("Computer time (core-hours)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.875), ncol=2, columnspacing=1.4)
add_title(fig, "The AI only saves time once you check more designs than it learned from",
          "Total computer time. Both scales go up in steps of ten.")  # fmt: skip
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/cost.png")
print("\nSaved results/cost_wings.csv, results/cost.csv and figures/cost.png")
