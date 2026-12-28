"""Search for low-drag cars, and check whether the model can be trusted to find them.

The check uses real simulations: a model that never saw the 100 lowest-drag cars has to pick
the best car for each amount of space inside. Its picks have all been simulated.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aero_copilot.cars import load_cars, load_split
from aero_copilot.export import save_car
from aero_copilot.optimise import lowest_drag, volume
from aero_copilot.plotting import GRID, SERIES, add_title, use_style
from aero_copilot.shape import SIZES, CarShape
from aero_copilot.simple_models import fit, make_models
from aero_copilot.trust import Familiarity, RangePredictor

# Litres inside the car. For all of these, the best car is one the model has not seen
SPACES = range(80, 121, 5)

cars = load_cars().dropna()
space = volume(cars)
limits = cars[SIZES].agg(["min", "max"])
hidden = cars.index.intersection(load_split("low_drag")["test"])


def model_for(some):
    return RangePredictor(fit(make_models()["Smooth curve"], some, "cd")), Familiarity(some)


partial, _ = model_for(cars.drop(hidden))
full, familiar = model_for(cars)

rows = []
for litres in SPACES:
    big_enough = cars[space >= litres]
    middle, low, high = partial(big_enough)
    pick = middle.argmin()
    drag = big_enough["cd"]
    design = lowest_drag(full, limits, litres, familiar)
    new, new_low, new_high = (float(value[0]) for value in full(design))
    rows.append({
        "space": litres,
        "cars": len(big_enough),
        "picked_car": big_enough.index[pick],
        "picked_low": low[pick],
        "picked_predicted": middle[pick],
        "picked_high": high[pick],
        "picked_simulated": drag.iloc[pick],
        "picked_place": int((drag < drag.iloc[pick]).sum()) + 1,
        "best_simulated": drag.min(),
        "best_was_hidden": drag.idxmin() in hidden,
        "new_low": new_low,
        "new_predicted": new,
        "new_high": new_high,
    } | design[SIZES].iloc[0].round(1).add_prefix("new_").to_dict())

results = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
results.round(4).to_csv("results/optimised_cars.csv", index=False)
print("Picking from real cars, without having seen the best ones:")
print(results[["space", "cars", "picked_predicted", "picked_simulated", "picked_place",
               "best_simulated"]].round(3).to_string(index=False))
print("\nDesigning new cars, which nobody has simulated:")
print(results[["space", "best_simulated", "new_low", "new_predicted", "new_high"]]
      .round(3).to_string(index=False))

use_style()
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
fig.subplots_adjust(left=0.075, right=0.98, top=0.73, bottom=0.12, wspace=0.1)
for ax, kind, name in [(left, "picked", "Its pick, predicted"), (right, "new", "New design, predicted")]:
    ax.vlines(results["space"], results[f"{kind}_low"], results[f"{kind}_high"], color=SERIES[1],
              alpha=0.35, lw=5, zorder=1)
    ax.scatter(results["space"], results[f"{kind}_predicted"], s=70, color=SERIES[1],
               edgecolor="white", linewidth=1.5, zorder=3, label=name)
    ax.set(xlabel="Least space inside (litres)", xlim=(77, 123))
    ax.grid(axis="x", visible=False)
left.scatter(results["space"], results["picked_simulated"], s=70, color=SERIES[0],
             edgecolor="white", linewidth=1.5, zorder=4, label="Its pick, simulated")
for ax in (left, right):
    ax.plot(results["space"], results["best_simulated"], color="#666666", lw=1.5,
            ls=(0, (4, 2.7)), zorder=2, label="Best simulated car")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.0), ncol=3, handletextpad=0.3,
              columnspacing=0.9, borderaxespad=0.1, fontsize=9)
left.set_ylabel("Drag coefficient")
close = int((results["picked_simulated"] - results["best_simulated"] < 0.01).sum())
add_title(fig, f"The model picks a near-best car in {close} of {len(results)} searches",
          "Left: choosing from real cars, without having seen the 100 best. "
          "Right: new designs, not simulated yet.")
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/optimised_cars.png")

# Redesign the middle car, keeping the space inside, and save it for CAD
start = cars[SIZES].median()
best = lowest_drag(full, limits, volume(start.to_frame().T).iloc[0], familiar, start)
Path("designs").mkdir(exist_ok=True)
for kind in ["stl", "step"]:
    Path(f"designs/low_drag_car.{kind}").write_bytes(save_car(CarShape(*best[SIZES].iloc[0]), kind))
print("\nSaved figures/optimised_cars.png and designs/low_drag_car.stl and .step")
