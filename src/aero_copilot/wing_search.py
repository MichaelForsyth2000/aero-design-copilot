"""Search for wings with less drag: simulate a spread of designs, learn from them, pick a new one."""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, Matern, WhiteKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aero_copilot.trust import RangePredictor
from aero_copilot.wing import Wing

# What may change, and how far. The outline from above, the maximum thickness and the lift all
# stay the same, because less of any of them is an easy way to cut drag that makes a worse wing.
LIMITS = {
    "twist_inner": (-3.0, 1.0),  # degrees nose up, compared with the root
    "twist_outer": (-5.0, 1.0),
    "twist_tip": (-7.0, 1.0),
    "camber": (0.0, 0.03),
    "rear_camber": (0.0, 0.015),
    "rear_thickness": (0.0, 1.5),
}
NAMES = list(LIMITS)


def to_wing(design):
    """The wing described by one row of numbers."""
    twist = (0.0, *(float(design[name]) for name in NAMES[:3]))
    return Wing(twist=twist, **{name: float(design[name]) for name in NAMES[3:]})


def spread_out(count, seed=0):
    """Designs spread evenly over the limits, so that each one teaches the model something new."""
    places = qmc.LatinHypercube(len(NAMES), rng=seed, optimization="random-cd").random(count)
    return pd.DataFrame(qmc.scale(places, *zip(*LIMITS.values())), columns=NAMES).round(4)


def learn(wings, target):
    """A smooth curve through the simulated wings. It gives a prediction, a low and a high end."""
    # A bowl shape, plus smooth departures from it, plus a little noise. Leaving out each of the 40
    # wings in turn, this missed by less than the kernel used for the cars
    bowl = ConstantKernel(1, (1e-4, 1e3)) * DotProduct(1, (0.1, 100)) ** 2
    departures = ConstantKernel(1, (1e-3, 1e3)) * Matern(2, (0.5, 30), nu=2.5)
    kernel = bowl + departures + WhiteKernel(1e-3, (1e-6, 1))
    curve = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=0)
    model = make_pipeline(StandardScaler(), curve)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(wings[NAMES], wings[target])
    return RangePredictor(model, NAMES)


def pick(drag, lift_centre, furthest_out):
    """The design with the lowest drag at the top of its range, so a wild guess is not rewarded.

    Lift acting further out bends the wing more where it meets the body, so it has a limit.
    """

    def cost(places):
        designs = pd.DataFrame(places.T, columns=NAMES)
        too_far = np.clip(lift_centre(designs)[0] - furthest_out, 0, None)
        return drag(designs)[2] + 1e5 * too_far

    best = differential_evolution(
        cost, list(LIMITS.values()), popsize=20, tol=1e-6, rng=0, vectorized=True, updating="deferred"
    )
    return pd.DataFrame([best.x], columns=NAMES)
