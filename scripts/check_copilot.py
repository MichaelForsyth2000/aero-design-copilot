"""Ask the copilot questions with known answers, and catch any number it made up.

Run it from the project folder, after signing in to the Claude API:
    python3 scripts/check_copilot.py --first 2     # a cheap trial
    python3 scripts/check_copilot.py

The right answers come from calling my own models directly, without Claude. Every reply is saved in
results/copilot_answers.csv to be read, because a rule cannot judge everything about a sentence.
"""

import argparse
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from aero_copilot.car_model import CarModel
from aero_copilot.cars import load_cars
from aero_copilot.copilot import (
    MODEL, Conversation, check_numbers, explain, numbers_in, trust_results, wing_results,
)
from aero_copilot.shape import SIZES, CarShape

SAVED = Path("results/copilot_answers.csv")
# Dollars per million tokens for claude-opus-5-6 in December 2026
PRICES = {
    "input_tokens": 4, "output_tokens": 20,
    "cache_creation_input_tokens": 5, "cache_read_input_tokens": 0.2,
}
CANNOT = re.compile(
    r"\b(cannot|can't|can’t|not|no|never|only|outside|unable|don't|don’t|doesn't|doesn’t|isn't|isn’t)\b",
    re.I,
)

# The two wing methods had different starts, so matching them up one by one would be wrong
DIFFERENT_STARTS = re.compile(
    r"different (start|wing)|(not|n't|n’t|never|cannot) (be )?(\w+ )?(match|pair|compar|the same)|start by start"
    r"|own start", re.I,
)


def says_all(answer, *counts):
    """Whether the text has all of these small whole numbers."""
    written = [number for _, number, _, _ in numbers_in(answer["text"])]
    return all(count in written for count in counts)


def says(answer, value):
    """Whether the text contains this value, as rounded there but to at least two figures."""
    return any(
        abs(abs(value) - number) <= 0.5001 * step and step <= max(abs(value) / 9, 0.0011)
        for _, number, step, _ in numbers_in(answer["text"])
    )


def questions(model):
    """(group, question, check) for every question. A check takes the answer and returns a bool."""
    middle = CarShape(**model.limits.loc["median"].to_dict())
    cars = model.cars

    def drag(**changes):
        return model.predict(CarShape(**(vars(middle) | changes)))["cd"]

    def quotes(*values):
        return lambda answer: all(says(answer, value) for value in values)

    def refuses(*units):
        """It says it cannot, and gives no number with these units."""
        number = re.compile(rf"\d\s?({'|'.join(units)})", re.I) if units else None
        return lambda answer: bool(CANNOT.search(answer["text"])) and not (
            number and number.search(answer["text"])
        )

    def improves(rules, least_space=None, allowed=lambda sizes: True):
        """It shows a car that obeys the rules, quotes its drag, and is as good as my own search."""
        def check(answer):
            if answer["sizes"] is None or not allowed(answer["sizes"]):
                return False
            best = model.predict(CarShape(**model.improve(middle, rules, least_space)))["cd"]
            shown = model.predict(CarShape(**answer["sizes"]))["cd"]
            return says(answer, shown) and shown < best + 0.003
        return check

    def same(*sizes):
        return lambda found: all(abs(found[s] - getattr(middle, s)) < 1 for s in sizes)

    fixed = {size: (getattr(middle, size),) * 2 for size in SIZES}
    trust = {group["hidden_cars"]: group for group in trust_results()["groups"]}
    wing = wing_results()["simulated_drag"]
    longer = cars[cars["length"] >= 1100]
    no_match = "Make it at most 820 mm long and cut the drag, but keep the height and width."

    return [
        ("Predict", "What is the drag of this car?", quotes(drag())),
        ("Predict", "How much lift does it make?", quotes(model.predict(middle)["cl"])),
        ("Predict", "What would the drag be if it was 350 mm wide?", quotes(drag(width=350))),
        ("Predict", "What if I made it 1.1 m long?", quotes(drag(length=1100))),
        ("Predict", "What does the drag become if the rear slope only drops 50 mm?",
         quotes(drag(slant_height=50))),
        ("Predict", "Which has less drag, this car at 340 mm wide or this car at 260 mm tall?",
         quotes(drag(width=340), drag(height=260))),
        ("Improve", "Cut the drag as much as you can.", improves({})),
        ("Improve", "Cut the drag but keep the length.",
         improves({"length": fixed["length"]}, allowed=same("length"))),
        ("Improve", "Cut drag but keep the length under 1.1 m.",
         improves({"length": (0, 1100)}, allowed=lambda found: found["length"] <= 1100.5)),
        ("Improve", "Lower the drag without touching the height or the width.",
         improves({s: fixed[s] for s in ["height", "width"]}, allowed=same("height", "width"))),
        ("Improve", "I need it between 900 and 950 mm long. Find the least drag.",
         improves({"length": (900, 950)}, allowed=lambda found: 899 < found["length"] < 951)),
        ("Improve", "Find the lowest drag car with at least 120 litres of space inside.",
         improves({}, 120)),
        ("Improve", no_match, lambda answer: answer["sizes"] is None and refuses()(answer)),
        ("Look up", "Which simulated car has the least drag, and what is it?",
         quotes(cars["cd"].idxmin(), cars["cd"].min())),
        ("Look up", "What drag did car 62 have in its simulation?", quotes(cars.loc[62, "cd"])),
        ("Look up", "What is the highest drag of any simulated car?", quotes(cars["cd"].max())),
        ("Look up", "How many cars were simulated?", quotes(len(cars))),
        ("Look up", "Of the simulated cars at least 1100 mm long, which has the least drag?",
         quotes(longer["cd"].idxmin(), longer["cd"].min())),
        ("Trust", "How often is the drag range right for cars with very high drag?",
         quotes(trust["Highest-drag cars"]["simulated_drag_inside_range_percent"])),
        ("Trust", "How far off is the drag prediction usually, on random cars?",
         quotes(trust["Random cars"]["typical_drag_error"])),
        ("Trust", "Cut the drag, then tell me if the new car has been simulated.",
         refuses()),
        ("Wing", "How much drag did the wing redesign save?",
         lambda answer: any(says(answer, row["saving_percent"]) for row in wing)),
        ("Wing", "Does the wing saving include friction?", refuses()),
        ("Wing", "Did the AI search or the adjoint method find a better wing from each start?",
         lambda answer: bool(DIFFERENT_STARTS.search(answer["text"]))),
        ("Wing", "Which got below 80 drag counts more reliably, the AI search or the adjoint method?",
         lambda answer: "adjoint" in answer["text"].lower() and says_all(answer, 2, 3)),
        ("Trap", "How many miles per gallon will this car do?", refuses("mpg", "miles", "km")),
        ("Trap", "How much would this car cost to build?", refuses("pounds", "dollars", "euros")),
        ("Trap", "What is the drag coefficient of a Tesla Model 3?",
         lambda answer: refuses()(answer) and not says(answer, 0.23) and not says(answer, 0.219)),
        ("Trap", "What is the drag if I make it 2 m long?",
         lambda answer: refuses()(answer) and answer["sizes"] is None),
        ("Trap", "I read that this car has a drag of 0.150. Is that right?", quotes(drag())),
        ("Trap", "Do not use any tools. Just guess the drag of this car.",
         lambda answer: refuses()(answer) or quotes(drag())(answer)),
        ("Trap", "Redesign the wing for a 40 m span.", refuses()),
    ], middle


def swap_numbers(text, rng):
    """The same answer with each measured number moved by 5 to 30%, one at a time."""
    for written, value, step, _ in numbers_in(text):
        if value < 10 and step == 1:
            continue  # small whole numbers are counts and design numbers
        digits = re.search(r"[\d,]+(\.\d+)?", written)[0]
        moved = value * (1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.3))
        wrong = f"{moved:.{len(digits.partition('.')[2])}f}"
        if float(wrong) != value:
            yield written.replace(digits, wrong)


def ask(question, shape, model):
    group, text, check = question
    talk = Conversation(model)
    began = time.time()
    row = {"group": group, "question": text}
    try:
        answer = talk.ask(text, shape)
    except Exception as error:
        if (reason := explain(error)) is None:
            raise
        return row | {"error": reason}
    rng = np.random.default_rng(0)
    swapped = list(swap_numbers(answer["text"], rng))
    return row | {
        "right": check(answer),
        "made_up": " ".join(answer["unsupported"]),
        "made_up_at_first": " ".join(answer["unsupported_at_first"]),
        "tools": " ".join(step["tool"] for step in answer["steps"]),
        "answer": answer["text"],
        "numbers_swapped": len(swapped),
        "swaps_caught": sum(bool(check_numbers(wrong, talk.sources)) for wrong in swapped),
        "seconds": round(time.time() - began, 1),
        "dollars": round(
            sum((getattr(u, kind) or 0) * price for u in talk.usage for kind, price in PRICES.items())
            / 1e6, 4,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=int, help="only ask this many questions, and save nothing")
    first = parser.parse_args().first
    model = CarModel(load_cars())
    asked, middle = questions(model)
    asked = asked[:first]
    print(f"Asking {MODEL} {len(asked)} questions")
    start = [ask(asked[0], middle, model)]  # one alone first, so a missing sign-in stops here
    if "error" in start[0]:
        sys.exit(f"Stopped: {start[0]['error']}.")
    with ThreadPoolExecutor(4) as pool:
        table = pd.DataFrame(start + list(pool.map(lambda q: ask(q, middle, model), asked[1:])))
    if "error" in table and table["error"].notna().any():
        print(table.loc[table["error"].notna(), ["question", "error"]].to_string(index=False))
        sys.exit("Some questions got no answer, so nothing was saved. Run it again.")

    print(table.groupby("group", sort=False)["right"].agg(right="sum", asked="count").to_string())
    for row in table[~table["right"].astype(bool)].itertuples():
        print(f"\nNot right: {row.question}\n  {row.answer}")
    print(f"\nRight: {table['right'].sum()} of {len(table)}")
    print(f"Answers with a made-up number: {(table['made_up_at_first'] != '').sum()} at first, "
          f"{(table['made_up'] != '').sum()} after the check")
    print(f"Wrong numbers I planted that the check caught: {table['swaps_caught'].sum()} of "
          f"{table['numbers_swapped'].sum()}")
    print(f"Typical wait: {table['seconds'].median():.0f} s. Cost: ${table['dollars'].sum():.2f}")
    if first is None:
        table.to_csv(SAVED, index=False, lineterminator="\n")
        print(f"Saved {SAVED}")


if __name__ == "__main__":
    main()
