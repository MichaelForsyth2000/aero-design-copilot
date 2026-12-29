"""What a model costs next to running every simulation, with its training simulations counted."""

import time

import numpy as np

from aero_copilot.own_data import RANDOM, make_tests, train


def seconds_for(job, repeats=5):
    """How long a job takes: the middle of a few tries, because one try can be unlucky."""
    times = []
    for _ in range(repeats):
        began = time.perf_counter()
        job()
        times.append(time.perf_counter() - began)
    return float(np.median(times))


def error_by_size(table, inputs, target, sizes, draws=3):
    """Typical error on hidden random designs, for models trained on fewer simulations."""
    rng, pairs = np.random.default_rng(0), make_tests(table, inputs, target)[RANDOM]
    errors = {}
    for size in sizes:
        if size > min(len(shown) for shown, _ in pairs):
            raise ValueError(f"Hiding a fifth of {len(table)} designs leaves too few to train on {size}.")
        misses = []
        for shown, hidden in pairs:
            new = table.iloc[hidden]
            for _ in range(draws):
                known = table.iloc[rng.choice(shown, size, replace=False)]
                middle = train(known, inputs, target)(new)[0]
                misses.extend(np.abs(middle - new[target]))
        errors[size] = float(np.mean(misses))
    return errors


def pays_off_after(simulation, training, prediction):
    """How many designs you must check before the model has cost less than simulating them all.

    All in the same unit of time: one simulation, everything needed to train, one prediction.
    """
    if prediction >= simulation:
        return None  # a model this slow never pays off
    return int(training // (simulation - prediction)) + 1
