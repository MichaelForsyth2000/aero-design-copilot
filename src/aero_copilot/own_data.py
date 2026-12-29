"""Train on a table of someone's own simulations, then test how far the model can be trusted.

The table has one row per simulated design: the numbers that describe the design, and the
result the simulation gave.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import GroupKFold

from aero_copilot.simple_models import fit, make_models, score
from aero_copilot.trust import Familiarity, RangePredictor

FEWEST = 30  # designs needed before the tests mean anything
MOST = 3000  # the smooth curve gets very slow beyond this
HIDDEN = 0.2  # share of the designs hidden in each test
MOST_SURPRISES = 0.2  # the ranges aim to miss 10%, and small tests vary by luck
RANDOM, LOWEST, HIGHEST, UNUSUAL = TESTS = [
    "Random designs", "Lowest results", "Highest results", "Unusual designs",
]


def check_table(table, inputs, target):
    """The usable rows, and a list of what was left out. Stops if the table cannot be used."""
    columns = [*inputs, target]
    if target in inputs:
        raise ValueError(f"{target} is what the model predicts, so it cannot be an input too.")
    if len(set(inputs)) < len(inputs):
        raise ValueError("An input is listed twice.")
    missing = [name for name in columns if name not in table]
    if missing:
        raise ValueError(f"No column called {', '.join(missing)}. The table has: "
                         f"{', '.join(map(str, table.columns))}")
    numbers = table[columns].apply(pd.to_numeric, errors="coerce").astype(float)
    usable = np.isfinite(numbers).all(axis=1)
    notes = []
    if (~usable).any():
        notes.append(f"Left out {(~usable).sum()} rows with a gap or something that is not a number")
    # The same design twice would let the model see the answer to a test
    kept = numbers[usable].groupby(inputs, as_index=False, sort=False)[target].mean()
    if len(kept) < usable.sum():
        notes.append(f"Averaged {usable.sum() - len(kept)} repeats of the same design")
    fixed = [name for name in columns if kept[name].nunique() == 1]
    if len(kept) and fixed:
        raise ValueError(f"{', '.join(fixed)} never changes, so there is nothing to learn from it.")
    if not FEWEST <= len(kept) <= MOST:
        raise ValueError(f"There are {len(kept)} usable designs. This needs {FEWEST} to {MOST}.")
    return kept, notes


def scaled(table, inputs):
    return ((table[inputs] - table[inputs].mean()) / table[inputs].std()).to_numpy()


def look_alikes(table, inputs):
    """Give near-copies the same number, so a test never hides a design but shows its twin.

    Searches leave many almost identical designs near the best one. Near means a tenth of the
    usual distance between two designs.
    """
    usual = np.sqrt(2 * len(inputs))
    return AgglomerativeClustering(
        n_clusters=None, linkage="single", distance_threshold=0.1 * usual
    ).fit_predict(scaled(table, inputs))


def make_tests(table, inputs, target):
    """For each test, the pairs of (rows to train on, rows to hide)."""
    rows, count = np.arange(len(table)), round(HIDDEN * len(table))
    order = np.argsort(table[target].to_numpy(), kind="stable")
    # Unusual means far from the other designs: the distance to the fifth nearest one
    distances = Familiarity(table, inputs).search.kneighbors()[0][:, -1]
    hidden = {LOWEST: order[:count], HIGHEST: order[-count:],
              UNUSUAL: np.argsort(distances)[-count:]}
    groups = look_alikes(table, inputs)
    folds = min(round(1 / HIDDEN), len(set(groups)))
    if folds < 2:
        raise ValueError("The designs are all nearly the same, so there is no way to test a model.")
    random = GroupKFold(folds, shuffle=True, random_state=0).split(rows, groups=groups)
    return {RANDOM: list(random)} | {
        name: [(np.setdiff1d(rows, some), some)] for name, some in hidden.items()
    }


def train(table, inputs, target):
    return RangePredictor(fit(make_models(inputs)["Smooth curve"], table, target, inputs), inputs)


def run_tests(table, inputs, target):
    """A prediction and range for every hidden design, each made by a model that never saw it."""
    parts = []
    for test, pairs in make_tests(table, inputs, target).items():
        for shown, hidden in pairs:
            known, new = table.iloc[shown], table.iloc[hidden]
            middle, low, high = train(known, inputs, target)(new)
            line = fit(make_models(inputs)["Straight line"], known, target, inputs)
            parts.append(pd.DataFrame({
                "test": test, "simulated": new[target].to_numpy(), "predicted": middle,
                "low": low, "high": high, "straight_line": line.predict(new[inputs]),
            }))
    return pd.concat(parts, ignore_index=True)


def summarise(answers, close_enough):
    """One row per test: how far off, how often inside the range, and whether it passed.

    A surprise is a design outside its range and further off than close enough. Being just
    outside a very narrow range does no harm, so that alone does not count.
    """
    rows = []
    for test in TESTS:
        part = answers[answers["test"] == test]
        scores = score(part["simulated"].to_numpy(), part["predicted"].to_numpy())
        inside = part["simulated"].between(part["low"], part["high"])
        misses = (part["predicted"] - part["simulated"]).abs()
        surprises = (~inside & (misses > close_enough)).mean()
        rows.append({
            "test": test, "designs": len(part),
            "typical_error": scores["typical_error"],
            "straight_line_error": (part["straight_line"] - part["simulated"]).abs().mean(),
            "bias": scores["bias"], "ranking": scores["ranking"], "inside_range": inside.mean(),
            "surprises": surprises,
            "passed": bool(scores["typical_error"] <= close_enough and surprises <= MOST_SURPRISES),
        })
    return pd.DataFrame(rows).set_index("test")


def verdict(summary):
    """The answer in a sentence, with what to do about it."""
    failed = list(summary.index[~summary["passed"]])
    if not failed:
        return "YES", "It passed all four tests. Still simulate the design you choose."
    if RANDOM in failed:
        return "NOT YET", ("It is not reliable even on designs like the ones you simulated. "
                           "Simulate more before using it.")
    names = " and ".join(name.lower() for name in failed)
    return "PARTLY", (f"It works for designs like the ones you simulated, but failed on: {names}. "
                      "Simulate more of those before relying on it there.")


def error_with_half(table, inputs, target):
    """Typical error on random designs when training on only half the simulations."""
    rng, misses = np.random.default_rng(0), []
    for shown, hidden in make_tests(table, inputs, target)[RANDOM]:
        half = table.iloc[rng.permutation(shown)[: len(shown) // 2]]
        middle = train(half, inputs, target)(table.iloc[hidden])[0]
        misses.extend(np.abs(middle - table[target].iloc[hidden]))
    return float(np.mean(misses))


def predict_new(table, inputs, target, summary, new):
    """Predictions for new designs, each with a range and a warning where one is needed."""
    missing = [name for name in inputs if name not in new]
    if missing:
        raise ValueError(f"The new designs have no column called {', '.join(missing)}.")
    numbers = new[inputs].apply(pd.to_numeric, errors="coerce").astype(float)
    if not len(new) or not np.isfinite(numbers).all(axis=None):
        raise ValueError("The new designs need a number in every input column.")
    middle, low, high = train(table, inputs, target)(numbers)
    outside = ((numbers < table[inputs].min()) | (numbers > table[inputs].max())).any(axis=1)
    unusual = outside | Familiarity(table, inputs).unusual(numbers)
    bottom, top = table[target].quantile([HIDDEN, 1 - HIDDEN])
    reasons = [
        (~summary.loc[RANDOM, "passed"] & np.ones(len(new), bool), "model failed its tests"),
        (unusual.to_numpy(), "unlike the simulated designs"),
        (~summary.loc[LOWEST, "passed"] & (middle < bottom), "model is unreliable for low results"),
        (~summary.loc[HIGHEST, "passed"] & (middle > top), "model is unreliable for high results"),
    ]
    warnings = ["; ".join(text for flags, text in reasons if flags[row]) for row in range(len(new))]
    return new.assign(**{f"predicted_{target}": middle, "low": low, "high": high,
                         "warning": warnings})
