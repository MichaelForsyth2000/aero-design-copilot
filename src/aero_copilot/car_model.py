"""Everything the dashboard and the copilot can ask about a car design."""

from dataclasses import asdict

import numpy as np
import pandas as pd

from aero_copilot.optimise import lowest_drag, volume, with_angles
from aero_copilot.shape import SIZES
from aero_copilot.simple_models import MEASUREMENTS, fit, make_models
from aero_copilot.trust import Familiarity, RangePredictor

MODEL = "Smooth curve"  # the best simple model in step 3


class CarModel:
    """Predicts drag and lift for a car, and searches for one with less drag."""

    def __init__(self, cars):
        self.cars = cars.dropna()  # car 500 has no published shape
        self.models = {
            target: RangePredictor(fit(make_models()[MODEL], self.cars, target))
            for target in ["cd", "cl"]
        }
        self.familiarity = Familiarity(self.cars)
        self.limits = self.cars[SIZES].agg(["min", "max", "median"])
        self.spread = self.cars[SIZES].std()

    def predict(self, shape):
        """Drag and lift with their ranges, and how close this shape is to the simulated cars."""
        # The eight measurements the simple models were trained on, as a one-row table
        row = with_angles(pd.DataFrame([asdict(shape)]))[MEASUREMENTS]
        gaps = ((self.cars[SIZES] - row[SIZES].iloc[0]) / self.spread).pow(2).sum(axis=1)
        drag, lift = (
            [float(value[0]) for value in self.models[target](row)] for target in ["cd", "cl"]
        )
        return {
            "cd": drag[0],
            "cl": lift[0],
            "cd_range": drag[1:],
            "cl_range": lift[1:],
            "unusual": bool(self.familiarity.unusual(row)[0]),
            "slant_angle": float(shape.slant_angle),
            "closest_car": int(gaps.idxmin()),
        }

    def improve(self, shape, rules=None, least_space=None):
        """The sizes of the lowest-drag car found with at least as much space inside as this one.

        rules narrows some sizes, as {"length": (low, high)}. least_space, in litres, replaces the
        space inside the starting car.
        """
        limits = self.limits.loc[["min", "max"]].copy()
        for size, (low, high) in (rules or {}).items():
            limits[size] = np.clip([low, high], *limits[size])
            if low > high or low > self.limits.loc["max", size] or high < self.limits.loc["min", size]:
                least, most = self.limits.loc[["min", "max"], size].round()
                raise ValueError(f"{size} has to be between {least:.0f} and {most:.0f} mm")
        row = pd.DataFrame([asdict(shape)])
        start = row.clip(self.limits.loc["min"], self.limits.loc["max"], axis=1)
        least = volume(start).iloc[0] if least_space is None else least_space
        start = start.clip(limits.loc["min"], limits.loc["max"], axis=1)
        found = lowest_drag(self.models["cd"], limits, least, self.familiarity, start.iloc[0])
        if volume(found).iloc[0] < 0.999 * least:
            raise ValueError(f"no car inside those limits has {least:.0f} litres of space")
        return found[SIZES].iloc[0].to_dict()
