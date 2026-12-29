"""Train on your own simulations and find out whether the model is good enough to trust.

Try it on this project's data:
    python3 scripts/train_on_your_data.py --example wings
    python3 scripts/train_on_your_data.py --example cars

Use your own table, with one row per simulated design:
    python3 scripts/train_on_your_data.py my_runs.csv --inputs length width angle --predict drag
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aero_copilot.cars import load_cars
from aero_copilot.own_data import (
    RANDOM, TESTS, check_table, error_with_half, predict_new, run_tests, summarise, verdict,
)
from aero_copilot.plotting import MUTED, SERIES, add_title, use_style
from aero_copilot.simple_models import MEASUREMENTS
from aero_copilot.wing_search import NAMES

WINGS = ["results/wings.csv", "results/smart_search.csv", "results/adjoint.csv"]

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("tables", nargs="*", help="one or more CSV files with the same columns")
parser.add_argument("--inputs", nargs="+", help="the columns that describe a design")
parser.add_argument("--predict", help="the column to predict")
parser.add_argument("--close-enough", type=float,
                    help="the typical error you can accept (default: 5%% of a typical result)")
parser.add_argument("--new", help="a CSV of designs that have not been simulated, to predict")
parser.add_argument("--name", help="what to call the saved files")
parser.add_argument("--example", choices=["wings", "cars"], help="use this project's simulations")
options = parser.parse_args()

if options.example and (options.tables or options.inputs or options.predict):
    parser.error("--example already chooses the table and columns, so leave those out")
if not options.example and not (options.tables and options.inputs and options.predict):
    parser.error("give a table, --inputs and --predict, or try --example wings")
try:
    if options.example == "cars":
        table, inputs, target = load_cars(), MEASUREMENTS, "cd"
    else:
        table = pd.concat([pd.read_csv(path) for path in options.tables or WINGS])
        inputs, target = options.inputs or NAMES, options.predict or "drag"
    designs, notes = check_table(table, inputs, target)
    new = pd.read_csv(options.new) if options.new else None
except (OSError, ValueError) as problem:
    parser.exit(1, f"Cannot use this data. {problem}\n")

name = options.name or options.example or Path(options.tables[0]).stem
close_enough = options.close_enough or 0.05 * designs[target].abs().median()
print(f"{len(designs)} designs, {len(inputs)} inputs, predicting {target}")
for note in notes:
    print(note)
print("Testing on designs the model has not seen...")
answers = run_tests(designs, inputs, target)
summary = summarise(answers, close_enough)
half, full = error_with_half(designs, inputs, target), summary.loc[RANDOM, "typical_error"]
answer, reason = verdict(summary)

shown = summary.assign(inside_range=summary["inside_range"].map("{:.0%}".format),
                       surprises=summary["surprises"].map("{:.0%}".format),
                       passed=summary["passed"].map({True: "yes", False: "NO"}))
print()
print(shown.to_string(float_format="{:.3g}".format))
print(f"\nTo pass, the typical error must be {close_enough:.3g} or less, with at most 20% surprises "
      "(outside the range and further off than that).")
print(f"Good enough to trust? {answer}. {reason}")
print(f"More simulations: the typical error was {half:.3g} with half of them and {full:.3g} "
      "with all of them.")

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
summary.round(4).to_csv(f"results/own_data_{name}.csv")
saved = [f"results/own_data_{name}.csv", f"figures/own_data_{name}.png"]
if new is not None:
    try:
        predictions = predict_new(designs, inputs, target, summary, new)
    except ValueError as problem:
        parser.exit(1, f"Cannot predict the new designs. {problem}\n")
    predictions.to_csv(f"results/predictions_{name}.csv", index=False)
    saved.append(f"results/predictions_{name}.csv")

use_style()
fig, axes = plt.subplots(2, 2, figsize=(8, 8.4), sharex=True, sharey=True)
fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.08, hspace=0.24, wspace=0.08)
values = answers[["simulated", "predicted"]]
low, high = values.min(axis=None), values.max(axis=None)
edge = 0.05 * (high - low)
limits = (low - edge, high + edge)
for ax, test in zip(axes.flat, TESTS):
    part, row = answers[answers["test"] == test], summary.loc[test]
    colour = SERIES[0] if row["passed"] else SERIES[1]
    ax.plot(limits, limits, color=MUTED, lw=1.2, ls=(0, (4, 2.7)), zorder=1)
    ax.vlines(part["simulated"], part["low"], part["high"], color=colour, lw=1.2, alpha=0.25)
    ax.scatter(part["simulated"], part["predicted"], s=30, color=colour, edgecolor="white",
               linewidth=0.7, zorder=3)
    ax.set(xlim=limits, ylim=limits)
    ax.set_title(f"{test}: {'passed' if row['passed'] else 'failed'}", loc="left", size=11,
                 weight="bold", pad=22)
    ax.text(0, 1.025, f"Typical error {row['typical_error']:.3g}, {row['inside_range']:.0%} "
            "inside the range", transform=ax.transAxes, color=MUTED, size=9.5)
for ax in axes[1]:
    ax.set_xlabel(f"Simulated {target}")
for ax in axes[:, 0]:
    ax.set_ylabel(f"Predicted {target}")
passed = int(summary["passed"].sum())
add_title(fig, f"Good enough to trust? {answer.capitalize()}: it passed {passed} of 4 tests",
          "Each dot is a hidden design, with its predicted range. The dashed line is a perfect "
          "prediction.")
fig.savefig(f"figures/own_data_{name}.png")
print("Saved " + ", ".join(saved))
