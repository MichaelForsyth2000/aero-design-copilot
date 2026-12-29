"""Work out how every design number affects drag, with SU2's adjoint method.

Trying each number in turn takes two more simulations per number. An adjoint works backwards from
the drag through the whole simulation instead, and finds how much drag changes when any point of
the mesh moves. One run covers every point, so it costs the same for 6 design numbers or 600.
"""

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from aero_copilot.su2 import read_history, read_table, run
from aero_copilot.wing import Size, build, flight_settings, number_points, read_about
from aero_copilot.wing_search import LIMITS, NAMES, to_wing

SETTINGS = {
    "MATH_PROBLEM": "DISCRETE_ADJOINT",
    "FIXED_CL_MODE": "NO",
    "RESTART_SOL": "NO",
    "ITER": 200,
    "CONV_FIELD": "RMS_ADJ_DENSITY",
    "CONV_RESIDUAL_MINVAL": -7,
    "CFL_ADAPT": "NO",
    "CFL_NUMBER": 300.0,
    "QUASI_NEWTON_NUM_SAMPLES": 40,  # learns from earlier iterations, and needs far fewer of them
    "HISTORY_OUTPUT": "( ITER, RMS_RES, SENSITIVITY )",
    "SCREEN_OUTPUT": "( INNER_ITER, WALL_TIME, RMS_ADJ_DENSITY, SENS_AOA )",
    "OUTPUT_FILES": "( RESTART_ASCII )",
}


def point_slopes(folder, wing, target):
    """How much DRAG or LIFT changes per metre each mesh point moves, and per degree of tilt.

    folder holds a finished simulation of this wing. This uses one core, because this version of
    SU2 gives wrong slopes when the work is shared between several.
    """
    folder = Path(folder)
    inside = folder / f"slopes {target.lower()}"  # its own folder, so that both can run at once
    inside.mkdir(exist_ok=True)
    shutil.copy(folder / "mesh.su2", inside / "mesh.su2")
    shutil.copy(folder / "restart.csv", inside / "solution.csv")
    settings = SETTINGS | {"OBJECTIVE_FUNCTION": target, "AOA": read_about(folder)["AOA"]}
    result = f"restart_adj_{'cd' if target == 'DRAG' else 'cl'}.csv"
    run(inside, flight_settings(wing) | settings, 1, "SU2_CFD_AD", result)
    end = read_table(inside / "history.csv").iloc[-1]
    if not end["rms[A_Rho]"] < -6:
        raise RuntimeError(f"The adjoint in {inside} did not settle")
    points = read_table(inside / result)
    return points[["Sensitivity_x", "Sensitivity_y", "Sensitivity_z"]].to_numpy(), end["Sens_AoA"]


def mesh_moves(design, size, name, step=0.002):
    """How far every mesh point moves per unit change in one design number."""
    low, high = LIMITS[name]
    step *= high - low
    kept, _ = number_points(size)
    ends = [build(to_wing(design | {name: design[name] + way * step}), size) for way in (-1, 1)]
    return (ends[1] - ends[0]).reshape(-1, 3)[kept] / (2 * step)


def drag_slopes(folder, design, size=Size()):
    """Counts of drag per unit change in each design number, with the lift held the same.

    folder holds a finished simulation of this design.
    """
    wing = to_wing(design)
    with ThreadPoolExecutor() as pool:
        drag, lift = pool.map(lambda target: point_slopes(folder, wing, target), ["DRAG", "LIFT"])
    # Tilting the wing also turns the directions called drag and lift, which SU2 leaves out
    now = read_history(Path(folder) / "history.csv").iloc[-1]
    drag_tilt = drag[1] + np.radians(now["lift"])
    lift_tilt = lift[1] - np.radians(now["drag"])
    # A change that adds lift lets the wing fly a little flatter, which saves some drag
    combined = drag[0] - drag_tilt / lift_tilt * lift[0]
    return pd.Series({name: 1e4 * (combined * mesh_moves(design, size, name)).sum() for name in NAMES})
