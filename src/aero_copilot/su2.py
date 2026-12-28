"""Run flow simulations with SU2, and read what comes back."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import vtk
from vtk.util.numpy_support import vtk_to_numpy

IMAGE = "aero-su2"  # built from docker/su2.Dockerfile

# Air without friction (Euler equations), flowing past half a wing beside a mirror.
# The method settings come from SU2's own ONERA M6 tutorial.
SETTINGS = {
    "SOLVER": "EULER",
    "FREESTREAM_PRESSURE": 101325.0,
    "FREESTREAM_TEMPERATURE": 288.15,
    "REF_DIMENSIONALIZATION": "FREESTREAM_VEL_EQ_ONE",
    "NUM_METHOD_GRAD": "WEIGHTED_LEAST_SQUARES",
    "CONV_NUM_METHOD_FLOW": "JST",
    "JST_SENSOR_COEFF": "( 0.5, 0.02 )",
    "TIME_DISCRE_FLOW": "EULER_IMPLICIT",
    "CFL_NUMBER": 25.0,
    "CFL_ADAPT": "YES",
    "CFL_ADAPT_PARAM": "( 0.1, 2.0, 25.0, 1e10 )",
    "LINEAR_SOLVER": "FGMRES",
    "LINEAR_SOLVER_PREC": "ILU",
    "LINEAR_SOLVER_ERROR": 1e-6,
    "LINEAR_SOLVER_ITER": 10,
    "MGLEVEL": 3,
    "MGCYCLE": "W_CYCLE",
    "MG_PRE_SMOOTH": "( 1, 2, 3, 3 )",
    "MG_POST_SMOOTH": "( 0, 0, 0, 0 )",
    "MG_CORRECTION_SMOOTH": "( 0, 0, 0, 0 )",
    "MG_DAMP_RESTRICTION": 0.9,
    "MG_DAMP_PROLONGATION": 0.9,
    "ITER": 400,
    "CONV_FIELD": "RMS_DENSITY",
    "CONV_RESIDUAL_MINVAL": -9,  # stop once the leftover error in the equations is this small
    "HISTORY_OUTPUT": "( ITER, RMS_RES, AERO_COEFF )",
    "SCREEN_OUTPUT": "( INNER_ITER, WALL_TIME, RMS_DENSITY, LIFT, DRAG )",
    "OUTPUT_FILES": "( SURFACE_PARAVIEW )",
    "SURFACE_FILENAME": "surface_flow",
    "TABULAR_FORMAT": "CSV",
}


def write_settings(folder, settings):
    """Save the standard settings plus these ones as run.cfg, the file SU2 reads."""
    lines = [f"{name}= {value}" for name, value in (SETTINGS | settings).items()]
    (Path(folder) / "run.cfg").write_text("\n".join(lines) + "\n")


def command(folder, cores, program="SU2_CFD"):
    """What to type to run SU2: directly if it is installed, otherwise through Docker."""
    run = ["mpirun", "-n", str(cores), program, "run.cfg"]
    if shutil.which(program):
        return run
    return [
        "docker", "run", "--rm", "--shm-size", "1g", "--user", f"{os.getuid()}:{os.getgid()}",
        "--volume", f"{Path(folder).resolve()}:/work", IMAGE, *run,
    ]


def simulate(folder, settings, cores=4):
    """Run one simulation in this folder, which must already hold the mesh. Returns its history."""
    folder = Path(folder)
    write_settings(folder, settings)
    # Old results would look like new ones if this run failed
    for old in ["history.csv", "surface_flow.vtu"]:
        (folder / old).unlink(missing_ok=True)
    with open(folder / "log.txt", "w") as log:
        ended = subprocess.run(command(folder, cores), cwd=folder, stdout=log, stderr=log)
    if ended.returncode or not (folder / "surface_flow.vtu").exists():
        end = "\n".join((folder / "log.txt").read_text().splitlines()[-15:])
        raise RuntimeError(f"SU2 stopped early. The end of {folder}/log.txt says:\n{end}")
    return read_history(folder / "history.csv")


def read_history(path):
    """One row per iteration: the leftover error (as a power of ten), lift, drag and bending."""
    history = pd.read_csv(path, skipinitialspace=True)
    history.columns = history.columns.str.strip().str.strip('"').str.strip()
    names = {"Inner_Iter": "iteration", "rms[Rho]": "leftover", "CL": "lift", "CD": "drag", "CMx": "bending"}
    return history[list(names)].rename(columns=names)


def read_wing(path):
    """The wing's surface with the flow on it."""
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    return reader.GetOutput()


def slice_wing(wing, y):
    """Pressure around the wing at one distance from the root.

    Returns the place along the chord (0 is the front edge, 1 the back), whether it is on the
    upper side, and the pressure coefficient.
    """
    plane = vtk.vtkPlane()
    plane.SetOrigin(0, y, 0)
    plane.SetNormal(0, 1, 0)
    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(wing)
    cutter.Update()
    cut = cutter.GetOutput()
    if not cut.GetNumberOfPoints():
        raise ValueError(f"the wing does not reach y = {y}")
    points = vtk_to_numpy(cut.GetPoints().GetData()).astype(float)
    pressure = vtk_to_numpy(cut.GetPointData().GetArray("Pressure_Coefficient")).astype(float)
    front, back = points[points[:, 0].argmin()], points[points[:, 0].argmax()]
    chord = back - front
    along = (points - front) @ chord / (chord @ chord)
    line = front[2] + along * chord[2]
    rows = pd.DataFrame({"along": along, "upper": points[:, 2] > line, "pressure": pressure})
    return rows.sort_values("along", ignore_index=True)


def pressure_at(rows, places, upper):
    """The simulated pressure at the places along the chord where it was measured."""
    side = rows[rows["upper"] == upper]
    return np.interp(places, side["along"], side["pressure"])
