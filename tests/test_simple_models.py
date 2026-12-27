import numpy as np
import pandas as pd
import pytest

from aero_copilot.simple_models import MEASUREMENTS, fit, make_models, score


@pytest.fixture
def made_up_cars():
    """Cars whose drag depends on width and rear slope in a way we chose."""
    rng = np.random.default_rng(0)
    cars = pd.DataFrame(rng.random((120, len(MEASUREMENTS))), columns=MEASUREMENTS)
    cars["cd"] = 0.2 + 0.1 * cars["width"] + 0.05 * cars["slant_angle"]
    return cars


@pytest.mark.parametrize("name", ["Straight line", "Trees", "Smooth curve"])
def test_models_beat_the_average(name, made_up_cars):
    train, test = made_up_cars[:80], made_up_cars[80:]
    errors = {
        which: score(
            test["cd"].to_numpy(),
            fit(make_models()[which], train, "cd").predict(test[MEASUREMENTS]),
        )["typical_error"]
        for which in [name, "Average"]
    }
    assert errors[name] < errors["Average"] / 2


def test_score_of_perfect_predictions():
    actual = np.array([0.2, 0.3, 0.4])
    assert score(actual, actual) == pytest.approx(
        {"typical_error": 0, "bias": 0, "r2": 1, "ranking": 1}
    )


def test_right_order_but_too_high():
    actual = np.array([0.2, 0.3, 0.4])
    result = score(actual, actual + 0.05)
    assert result["bias"] == pytest.approx(0.05)
    assert result["ranking"] == pytest.approx(1)
