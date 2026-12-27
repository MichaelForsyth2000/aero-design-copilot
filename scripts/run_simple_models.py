"""Test the simple models on ordinary cars and on kinds of car they have never seen."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aero_copilot.cars import load_cars, load_split
from aero_copilot.plotting import MUTED, add_title, use_style
from aero_copilot.simple_models import MEASUREMENTS, fit, make_models, score

TESTS = {
    "full": "Random cars",
    "geometry": "Unusual shapes",
    "high_drag": "Highest-drag cars",
    "low_drag": "Lowest-drag cars",
}

cars = load_cars().dropna()  # drops car 500, which has no published shape
rows = []
for split, test_name in TESTS.items():
    groups = load_split(split)
    train = cars.loc[cars.index.intersection(groups["train"])]
    test = cars.loc[cars.index.intersection(groups["test"])]
    for target in ["cd", "cl"]:
        for name, model in make_models().items():
            predicted = fit(model, train, target).predict(test[MEASUREMENTS])
            rows.append(
                {"test": test_name, "predicts": target, "model": name, "cars": len(test)}
                | score(test[target].to_numpy(), predicted)
            )

results = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
results.round(4).to_csv("results/simple_models.csv", index=False)
print("Drag:")
print(results.query("predicts == 'cd'").drop(columns="predicts").round(3).to_string(index=False))
print("\nLift is in results/simple_models.csv too")

# The picture: the best simple model, trained without the 100 lowest-drag cars
groups = load_split("low_drag")
train, ordinary, hidden = (
    cars.loc[cars.index.intersection(groups[part])] for part in ["train", "val", "test"]
)
model = fit(make_models()["Smooth curve"], train, "cd")
too_high = int((model.predict(hidden[MEASUREMENTS]) > hidden["cd"]).sum())

use_style()
fig, ax = plt.subplots(figsize=(7, 5.9))
fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.1)
limits = (0.17, 0.47)
ax.plot(limits, limits, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
ax.text(0.196, 0.182, "Perfect prediction", color=MUTED, size=9.5)
for group, label in [(ordinary, "Ordinary cars"), (hidden, "Lowest-drag cars")]:
    ax.scatter(group["cd"], model.predict(group[MEASUREMENTS]), s=52, edgecolor="white",
               linewidth=1, label=label)
ax.set(xlim=limits, ylim=limits, xlabel="Actual drag coefficient (from simulation)",
       ylabel="Predicted drag coefficient")
ax.set_xticks(np.arange(0.2, 0.46, 0.05))
ax.set_yticks(np.arange(0.2, 0.46, 0.05))
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.2,
          columnspacing=1.4, borderaxespad=0.1)
add_title(fig, f"Drag is overestimated for {too_high} of the {len(hidden)} best cars",
          "Simple model trained without the 100 lowest-drag cars, then tested on cars it had not seen")
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/simple_model_drag.png")
print("Saved figures/simple_model_drag.png")
