"""Train the 3D neural network and test it on kinds of car it has never seen.

First check how long training will take on your computer (about two minutes):
    python3 scripts/train_network.py --trial
"""

import argparse
from pathlib import Path

import pandas as pd

from aero_copilot.cars import load_cars, load_split
from aero_copilot.simple_models import score
from aero_copilot.training import (
    best_device, downloaded, field_error, load_surfaces, predict_cars, train,
)

# The same four tests as scripts/run_simple_models.py
TESTS = {
    "full": "Random cars",
    "geometry": "Unusual shapes",
    "high_drag": "Highest-drag cars",
    "low_drag": "Lowest-drag cars",
}
RESULTS = Path("results/network.csv")


def progress(step, loss, seconds):
    if step % 500 == 0:
        print(f"  step {step}, error {loss:.3f}, {seconds / 60:.1f} min", flush=True)


def trial(cars, steps, device):
    """Time a minute of training, on up to 100 of the cars downloaded so far."""
    ready = downloaded(cars.index)[:100]
    if len(ready) < 10:
        raise SystemExit("Download at least 10 cars first, with scripts/download_cars.py")
    print(f"Training on {len(ready)} cars for one minute, using {device}")
    surfaces = load_surfaces(ready, cars, device)
    train(surfaces, steps=20)  # the first few steps are slow, so leave them out of the timing
    _, done = train(surfaces, steps, seconds=60)
    minutes = steps / done
    print(f"{done} steps in one minute")
    print(f"One full training run ({steps} steps) would take about {minutes:.0f} minutes")
    print(f"All {len(TESTS)} would take about {minutes * len(TESTS) / 60:.1f} hours")


def test(split, cars, steps, device):
    groups = {part: [run for run in runs if run in cars.index] for part, runs in load_split(split).items()}
    needed = groups["train"] + groups["test"]
    missing = len(needed) - len(downloaded(needed))
    if missing:
        raise SystemExit(f"{missing} cars are not downloaded yet. Run scripts/download_cars.py first.")

    print(f"{TESTS[split]}: training on {len(groups['train'])} cars")
    predictor, _ = train(load_surfaces(groups["train"], cars, device), steps, report=progress)
    Path("models").mkdir(exist_ok=True)
    predictor.save(f"models/network_{split}.pt")

    unseen = load_surfaces(groups["test"], cars, device)
    fields, forces = predict_cars(predictor, unseen)
    pressure_error = field_error(unseen.fields[..., :1], fields[..., :1])
    rows = []
    for column, target in enumerate(["cd", "cl"]):
        actual, predicted = (part[:, column].cpu().numpy() for part in [unseen.forces, forces])
        rows.append(
            {"test": TESTS[split], "predicts": target, "model": "3D network", "cars": len(actual)}
            | score(actual, predicted) | {"pressure_error": pressure_error}
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--trial", action="store_true", help="only measure the speed")
    parser.add_argument("--splits", nargs="+", choices=TESTS, default=list(TESTS))
    parser.add_argument("--steps", type=int, default=20_000)
    args = parser.parse_args()
    cars, device = load_cars().dropna(), best_device()
    if args.trial:
        return trial(cars, args.steps, device)

    for split in args.splits:
        new = test(split, cars, args.steps, device)
        # Save after every test, and replace that test's old rows, so you can stop and carry on
        if RESULTS.exists():
            old = pd.read_csv(RESULTS)
            new = pd.concat([old[old["test"] != TESTS[split]], new])
        RESULTS.parent.mkdir(exist_ok=True)
        new.round(4).to_csv(RESULTS, index=False)
        print(new[new["test"] == TESTS[split]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
