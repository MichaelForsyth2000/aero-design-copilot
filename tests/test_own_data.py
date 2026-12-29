import numpy as np
import pandas as pd
import pytest

from aero_copilot.own_data import (
    HIGHEST, LOWEST, RANDOM, TESTS, UNUSUAL, check_table, look_alikes, make_tests, predict_new,
    run_tests, summarise, verdict,
)

INPUTS = ["length", "angle"]


def simulations(count=60, noise=0.0):
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.uniform(-1, 1, (count, 2)), columns=INPUTS)
    table["drag"] = 10 + table["length"] + table["angle"] ** 2 + rng.normal(0, noise, count)
    return table


def summary_with(failed):
    return pd.DataFrame({"passed": [test not in failed for test in TESTS]}, index=TESTS)


def test_gaps_and_repeats_are_cleaned_up():
    table = simulations().astype(object)
    table.loc[0, "drag"] = "did not finish"
    table.loc[1, "angle"] = None
    table.loc[2, "drag"] = np.inf
    kept, notes = check_table(pd.concat([table, table.iloc[[5]]]), INPUTS, "drag")
    assert len(kept) == 57
    assert "3 rows" in notes[0] and "1 repeats" in notes[1]


@pytest.mark.parametrize("change, inputs, message", [
    (lambda table: table, ["length", "width"], "No column called width"),
    (lambda table: table, ["length", "drag"], "cannot be an input"),
    (lambda table: table, ["length", "length"], "listed twice"),
    (lambda table: table[:20], INPUTS, "20 usable designs"),
    (lambda table: table[:0], INPUTS, "0 usable designs"),
    (lambda table: table.assign(angle=1), INPUTS, "angle never changes"),
])
def test_unusable_tables_are_refused(change, inputs, message):
    with pytest.raises(ValueError, match=message):
        check_table(change(simulations()), inputs, "drag")


def test_a_hidden_design_is_never_trained_on_nor_is_its_twin():
    table = simulations()
    table = pd.concat([table, table[:10] + 1e-4], ignore_index=True)
    groups = look_alikes(table, INPUTS)
    assert (groups[:10] == groups[60:]).all()
    tests = make_tests(table, INPUTS, "drag")
    assert list(tests) == TESTS
    for pairs in tests.values():
        for shown, hidden in pairs:
            assert not set(shown) & set(hidden)
    for shown, hidden in tests[RANDOM]:
        assert not set(groups[shown]) & set(groups[hidden])
    shown, hidden = tests[LOWEST][0]
    assert table["drag"].iloc[hidden].max() <= table["drag"].iloc[shown].min()


def test_a_smooth_result_is_trusted_and_pure_noise_is_not():
    easy = simulations()
    assert verdict(summarise(run_tests(easy, INPUTS, "drag"), 0.5))[0] == "YES"
    random = easy.assign(drag=np.random.default_rng(1).normal(10, 3, len(easy)))
    assert verdict(summarise(run_tests(random, INPUTS, "drag"), 0.5))[0] == "NOT YET"


def test_the_verdict_names_what_failed():
    answer, reason = verdict(summary_with([HIGHEST, UNUSUAL]))
    assert answer == "PARTLY" and "highest results and unusual designs" in reason


def test_new_designs_get_a_warning_only_where_needed():
    table = simulations()
    new = pd.DataFrame({"length": [0.0, 5.0, 0.9], "angle": [0.0, 0.0, 0.9]})
    result = predict_new(table, INPUTS, "drag", summary_with([HIGHEST]), new)
    assert result["predicted_drag"].iloc[0] == pytest.approx(10, abs=0.2)
    assert (result["low"] <= result["high"]).all()
    assert result["warning"].iloc[0] == ""
    assert "unlike" in result["warning"].iloc[1]
    assert "high results" in result["warning"].iloc[2]
    with pytest.raises(ValueError, match="angle"):
        predict_new(table, INPUTS, "drag", summary_with([]), new[["length"]])
