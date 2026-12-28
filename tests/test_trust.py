import numpy as np
import pandas as pd
import pytest

from aero_copilot.shape import SIZES
from aero_copilot.simple_models import MEASUREMENTS, fit, make_models
from aero_copilot.trust import Familiarity, RangePredictor, past_misses


@pytest.fixture(scope="module")
def cars():
    """Made-up cars whose drag depends on two measurements, plus noise no model can predict."""
    rng = np.random.default_rng(0)
    cars = pd.DataFrame(rng.normal(size=(400, len(MEASUREMENTS))), columns=MEASUREMENTS)
    cars["cd"] = cars["width"] + np.sin(cars["height"]) + rng.normal(0, 0.3, 400)
    return cars


def test_nine_in_ten_new_cars_land_inside_the_range(cars):
    predictor = RangePredictor(fit(make_models()["Smooth curve"], cars[:150], "cd"))
    _, low, high = predictor(cars[150:])
    assert 0.84 < cars["cd"][150:].between(low, high).mean() < 0.96


def test_past_misses_match_leaving_each_car_out(cars):
    model = fit(make_models()["Smooth curve"], cars[:40], "cd")
    curve = model[-1]
    inputs, target = curve.X_train_, curve.y_train_
    kernel = curve.kernel_(inputs)
    for car in [0, 17]:
        rest = np.arange(40) != car
        weights = np.linalg.solve(kernel[np.ix_(rest, rest)], kernel[rest, car])
        spread = np.sqrt(kernel[car, car] - weights @ kernel[rest, car])
        miss = abs(target[car] - weights @ target[rest]) / spread
        assert past_misses(model)[car] == pytest.approx(miss, rel=1e-4)


def test_only_far_away_shapes_are_unusual(cars):
    familiarity = Familiarity(cars)
    assert familiarity.unusual(cars).mean() < 0.02
    far = pd.DataFrame([[6.0] * len(SIZES)], columns=SIZES)
    assert familiarity.unusual(far).all()
