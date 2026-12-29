"""Say how far a prediction can be trusted: a range around it, and a warning for unusual shapes."""

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.neighbors import NearestNeighbors

from aero_copilot.shape import SIZES
from aero_copilot.simple_models import MEASUREMENTS

INSIDE = 0.9  # how often the simulated value should land inside the range
NEIGHBOURS = 5


def past_misses(model):
    """How far off the smooth curve is on each training car when that car is left out.

    Counted in the curve's own idea of its uncertainty, so 2 means twice as far off as it
    expected. The formula gives the same answer as refitting without each car in turn, with
    the curve's settings kept the same (Rasmussen and Williams 2006, section 5.4.2).
    """
    curve = model[-1]
    # The same solver scikit-learn uses for its own uncertainty, so the two always agree
    half = solve_triangular(curve.L_, np.eye(len(curve.L_)), lower=True)
    spread = np.sqrt((half**2).sum(axis=0))
    return np.abs(curve.alpha_.ravel()) / spread


class RangePredictor:
    """A fitted smooth curve that also gives a low and a high value.

    The width comes from its past misses (conformal prediction), not from trusting the curve's
    own uncertainty. It holds for new cars like the training cars, and not for other kinds.
    """

    def __init__(self, model, columns=MEASUREMENTS):
        self.model, self.columns = model, columns
        misses = np.sort(past_misses(model))
        self.stretch = misses[min(int(np.ceil((len(misses) + 1) * INSIDE)), len(misses)) - 1]

    def __call__(self, cars):
        """The prediction, low end and high end for each car."""
        middle, spread = self.model.predict(cars[self.columns], return_std=True)
        return middle, middle - self.stretch * spread, middle + self.stretch * spread


class Familiarity:
    """Knows which shapes are close to the simulated cars and which are out on their own."""

    def __init__(self, cars, columns=SIZES):
        self.columns = columns
        self.middle, self.spread = cars[columns].mean(), cars[columns].std()
        self.search = NearestNeighbors(n_neighbors=NEIGHBOURS).fit(self.scale(cars))
        # Only one simulated car in a hundred is further from its neighbours than this
        self.limit = np.quantile(self.search.kneighbors()[0][:, -1], 0.99)

    def scale(self, cars):
        return ((cars[self.columns] - self.middle) / self.spread).to_numpy()

    def unusual(self, cars):
        return self.search.kneighbors(self.scale(cars))[0][:, -1] > self.limit
