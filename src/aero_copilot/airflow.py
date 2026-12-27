"""The air moving round a simulated car, on an upright slice through its middle.

The simulations were run over time and then averaged, so this is the average airflow.
Air arrives at speed 1, blowing towards +x.
"""

import tempfile
from pathlib import Path

import numpy as np
import vtk
from huggingface_hub import hf_hub_download
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from aero_copilot.cars import REPO, VERSION

AIRFLOW = Path("data/processed/airflow")
# The part of the slice we keep, in metres: x along the car, z up from the road
X = np.linspace(-1.6, 1.0, 521)
Z = np.linspace(0.0, 0.75, 151)


def load_airflow(run):
    """Air velocity along x and z at every grid point, shape (151, 521, 2). NaN inside the car.

    The first time you ask for a car, this downloads its slice (12 MB) and keeps a small copy.
    """
    path = AIRFLOW / f"car_{run:03d}.npy"
    if not path.exists():
        AIRFLOW.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as folder:
            name = f"run_{run}/slices/slice_y0.vtp"
            file = hf_hub_download(
                REPO, name, repo_type="dataset", revision=VERSION, local_dir=folder
            )
            reader = vtk.vtkXMLPolyDataReader()
            reader.SetFileName(file)
            reader.Update()
        np.save(path, to_grid(reader.GetOutput()))
    return np.load(path)


def to_grid(mesh):
    """Read the velocity off an uneven simulation mesh onto our regular grid."""
    x, z = np.meshgrid(X, Z)
    points = vtk.vtkPoints()
    places = np.stack([x, np.zeros_like(x), z], axis=-1).reshape(-1, 3)
    points.SetData(numpy_to_vtk(places, deep=True))
    grid = vtk.vtkPolyData()
    grid.SetPoints(points)
    probe = vtk.vtkProbeFilter()
    probe.SetInputData(grid)
    probe.SetSourceData(mesh)
    probe.ComputeToleranceOff()
    probe.SetTolerance(1e-3)  # so points exactly between two cells are not missed
    probe.Update()
    found = probe.GetOutput().GetPointData()
    velocity = vtk_to_numpy(found.GetArray("UMean"))[:, [0, 2]].astype("float32")
    velocity[vtk_to_numpy(found.GetArray("vtkValidPointMask")) == 0] = np.nan
    return velocity.reshape(len(Z), len(X), 2)


def follow(velocity, starts, steps, seconds):
    """Follow drops of smoke through the air. Returns positions (steps, drops, 2).

    A drop that leaves the slice or touches the car becomes NaN from then on.
    """
    last = np.array([len(X) - 1, len(Z) - 1])
    spacing = np.array([X[1] - X[0], Z[1] - Z[0]])
    corner = np.array([X[0], Z[0]])

    def speed_at(places):
        cell = (places - corner) / spacing
        outside = ~((cell >= 0) & (cell < last)).all(axis=1)
        cell[outside] = 0
        i, j = cell.astype(int).T
        a, b = (cell % 1).T[..., None]
        blend = (1 - b) * ((1 - a) * velocity[j, i] + a * velocity[j, i + 1])
        blend = blend + b * ((1 - a) * velocity[j + 1, i] + a * velocity[j + 1, i + 1])
        blend[outside] = np.nan
        return blend

    places = np.array(starts, dtype=float)
    path = [places]
    for _ in range(steps - 1):
        halfway = places + speed_at(places) * seconds / 2
        places = places + speed_at(halfway) * seconds
        path.append(places)
    return np.stack(path)
