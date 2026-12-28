"""Check how often the simulated value really lands inside the predicted range."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aero_copilot.cars import load_cars, load_split
from aero_copilot.plotting import MUTED, add_title, use_style
from aero_copilot.simple_models import fit, make_models
from aero_copilot.trust import INSIDE, Familiarity, RangePredictor

TESTS = {  # the same four tests as scripts/run_simple_models.py
    "full": "Random cars",
    "low_drag": "Lowest-drag cars",
    "geometry": "Unusual shapes",
    "high_drag": "Highest-drag cars",
}

cars = load_cars().dropna()
rows = []
for split, test_name in TESTS.items():
    groups = load_split(split)
    train = cars.loc[cars.index.intersection(groups["train"])]
    test = cars.loc[cars.index.intersection(groups["test"])]
    warned = Familiarity(train).unusual(test)
    for target in ["cd", "cl"]:
        predictor = RangePredictor(fit(make_models()["Smooth curve"], train, target))
        middle, low, high = predictor(test)
        inside = test[target].between(low, high)
        miss = (test[target] - middle).abs()
        rows.append({
            "test": test_name,
            "predicts": target,
            "cars": len(test),
            "inside_range": inside.mean(),
            "typical_width": (high - low).mean(),
            "warned": warned.mean(),
            "error_if_warned": miss[warned].mean(),
            "error_if_not": miss[~warned].mean(),
        })

results = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
results.round(4).to_csv("results/error_ranges.csv", index=False)
print(results.round(3).to_string(index=False))

table = results.pivot(index="test", columns="predicts", values="inside_range").loc[TESTS.values()]
use_style()
fig, ax = plt.subplots(figsize=(8, 4.4))
fig.subplots_adjust(left=0.2, right=0.96, top=0.74, bottom=0.14)
ax.axvline(INSIDE, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
ax.text(INSIDE - 0.01, 3.42, "Aim: 90%", color=MUTED, size=9.5, ha="right", va="center")
for (target, name), shift in zip({"cd": "Drag", "cl": "Lift"}.items(), [0.13, -0.13]):
    heights = [row + shift for row in range(len(table))][::-1]
    ax.scatter(table[target], heights, s=90, edgecolor="white", linewidth=1.5, label=name, zorder=2)
    for value, height in zip(table[target], heights):
        # Keep each number on the far side of its dot from the dashed line
        side = 1 if value > INSIDE else -1
        ax.annotate(f"{value:.0%}", (value, height), (10 * side, 0), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="center", color=MUTED, size=9.5)
ax.set(xlim=(0, 1.08), ylim=(-0.5, 3.6), xlabel="Share of cars inside their predicted range")
ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.set_yticks(range(len(table))[::-1], table.index)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.2,
          columnspacing=1.4, borderaxespad=0.1)
add_title(fig, "The ranges hold for low-drag cars but fail on high-drag ones",
          "How often the simulated value fell inside the range, on cars the model had not seen")
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/error_ranges.png")
print("Saved figures/error_ranges.png")
