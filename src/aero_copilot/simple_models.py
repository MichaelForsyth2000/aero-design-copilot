"""Simple models that predict drag or lift from a car's shape measurements.

They never see the 3D surface. The neural network has to beat them to be worth using.
"""

import warnings

from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aero_copilot.cars import SHAPE

MEASUREMENTS = list(SHAPE.values())


def make_models(columns=MEASUREMENTS):
    # One length scale per measurement, so the model can learn which ones matter
    curve = ConstantKernel() * Matern([1.0] * len(columns), nu=2.5) + WhiteKernel()
    return {
        "Average": DummyRegressor(),  # always guesses the average training car
        "Straight line": make_pipeline(StandardScaler(), RidgeCV()),
        "Trees": ExtraTreesRegressor(500, random_state=0, n_jobs=-1),
        "Smooth curve": make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                curve, normalize_y=True, n_restarts_optimizer=1, random_state=0
            ),
        ),
    }


def fit(model, cars, target, columns=MEASUREMENTS):
    with warnings.catch_warnings():
        # The curve model warns when a measurement turns out not to matter, which is fine
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(cars[columns], cars[target])


def score(actual, predicted):
    """How good a set of predictions is, measured four ways."""
    ranking = spearmanr(actual, predicted).statistic if len(set(predicted)) > 1 else 0.0
    return {
        "typical_error": mean_absolute_error(actual, predicted),
        "bias": float((predicted - actual).mean()),  # above zero means too high on average
        "r2": r2_score(actual, predicted),  # 1 is perfect, below 0 is worse than the average
        "ranking": ranking,  # 1 means the cars come out in exactly the right order
    }
