import numpy as np
import pandas as pd
import pytest

from aero_copilot.cost import error_by_size, pays_off_after, seconds_for


def test_the_break_even_is_the_first_number_of_designs_that_costs_less():
    for simulation, training, prediction in [(2, 280.5, 0.001), (1, 140, 0), (5, 3, 1)]:
        count = pays_off_after(simulation, training, prediction)
        assert training + count * prediction < count * simulation
        assert training + (count - 1) * prediction >= (count - 1) * simulation


def test_a_model_slower_than_the_simulation_never_pays_off():
    assert pays_off_after(1, 10, 1) is None


def test_the_time_is_the_middle_try(monkeypatch):
    clock = iter([0, 1, 10, 19, 20, 22])  # tries of 1, 9 and 2 seconds
    monkeypatch.setattr("aero_copilot.cost.time.perf_counter", lambda: next(clock))
    assert seconds_for(lambda: None, 3) == 2


def test_more_simulations_mean_a_smaller_error():
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.uniform(-1, 1, (80, 2)), columns=["length", "angle"])
    table["drag"] = 10 + np.sin(3 * table["length"]) + table["angle"] ** 2
    errors = error_by_size(table, ["length", "angle"], "drag", [8, 50], draws=1)
    assert errors[50] < errors[8] / 3
    with pytest.raises(ValueError, match="too few"):
        error_by_size(table, ["length", "angle"], "drag", [79])
