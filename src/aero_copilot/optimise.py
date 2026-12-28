"""Search for the car shape with the least drag."""

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from aero_copilot.shape import SIZES


def volume(sizes):
    """Space inside each car in litres, from the exact shape. Takes one row per car, in mm."""
    length, height, width, diameter, slant_length, slant_height = (sizes[s] / 100 for s in SIZES)
    radius = diameter / 2
    nose = 2 * (height + width) * radius**2 * (1 - np.pi / 4) - 4 * radius**3 * (5 / 3 - np.pi / 2)
    return length * height * width - nose - slant_length * slant_height / 2 * width


def with_angles(sizes):
    """Add the two measurements that follow from the rear slope's length and drop."""
    return sizes.assign(
        slant_surface=np.hypot(sizes["slant_length"], sizes["slant_height"]),
        slant_angle=np.degrees(np.arctan2(sizes["slant_height"], sizes["slant_length"])),
    )


def lowest_drag(drag, limits, least_volume, familiarity, start=None):
    """The six sizes with the least predicted drag, for a car with at least this much space inside.

    Without the volume rule it would mostly shrink the car. It searches for a low top end of the
    range, not a low prediction, and avoids unusual shapes, so it is not drawn to places where
    the model is only guessing. A start design makes sure the answer is no worse than that one.
    """

    def to_minimise(columns):
        sizes = with_angles(pd.DataFrame(columns.T, columns=SIZES))
        _, _, high = drag(sizes)
        missing = np.clip(1 - volume(sizes) / least_volume, 0, None).to_numpy()
        # Breaking a rule costs more than any drag it could save
        return high + 10 * missing + (missing > 0) + familiarity.unusual(sizes)

    bounds = list(zip(limits.loc["min", SIZES], limits.loc["max", SIZES]))
    found = differential_evolution(
        to_minimise, bounds, vectorized=True, updating="deferred", rng=0, popsize=20,
        maxiter=150, tol=1e-6, polish=False, x0=start,
    )
    return with_angles(pd.DataFrame([found.x], columns=SIZES))
