"""Read a car surface from the simulations and work out its drag and lift."""

from dataclasses import dataclass

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

# Every force in the dataset is divided by this one area (m²), whatever the car's size
REFERENCE_AREA = 0.112032
# Air pressure scale: half the air density times speed squared
DYNAMIC_PRESSURE = 0.5


@dataclass
class Surface:
    """One row per small patch of the car's skin."""

    centre: np.ndarray  # position in metres; air flows towards +x, z is up
    normal: np.ndarray  # direction pointing out of the car
    area: np.ndarray  # m²
    pressure: np.ndarray  # pressure coefficient
    friction: np.ndarray  # friction coefficient in x, y and z


def read_surface(path):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    return from_polydata(reader.GetOutput())


def from_polydata(mesh):
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(mesh)
    normals.ComputePointNormalsOff()
    normals.ComputeCellNormalsOn()
    normals.SplittingOff()
    normals.ConsistencyOff()  # keep the patches in their original order
    normals.Update()
    normal = vtk_to_numpy(normals.GetOutput().GetCellData().GetArray("Normals")).astype(float)

    sizes = vtk.vtkCellSizeFilter()
    sizes.SetInputData(mesh)
    sizes.Update()
    area = vtk_to_numpy(sizes.GetOutput().GetCellData().GetArray("Area")).astype(float)

    centres = vtk.vtkCellCenters()
    centres.SetInputData(mesh)
    centres.Update()
    centre = vtk_to_numpy(centres.GetOutput().GetPoints().GetData()).astype(float)

    # For a closed shape this sum is positive only if the normals point outwards
    if (centre * normal * area[:, None]).sum() < 0:
        normal = -normal

    data = mesh.GetCellData()
    pressure = vtk_to_numpy(data.GetArray("static(p)_coeffMean")).astype(float)
    # The solver stores the car's pull on the air, so flip the sign to get the drag on the car
    friction = -vtk_to_numpy(data.GetArray("wallShearStressMean")).astype(float) / DYNAMIC_PRESSURE
    return Surface(centre, normal, area, pressure, friction)


def drag_and_lift(surface):
    """Add up the push of pressure and the rub of friction over the whole car."""
    push = -surface.pressure[:, None] * surface.normal
    force = ((push + surface.friction) * surface.area[:, None]).sum(axis=0)
    return force[0] / REFERENCE_AREA, force[2] / REFERENCE_AREA


def sample_points(surface, count, rng):
    """Pick patches at random, with big patches more likely, so points cover the car evenly."""
    chance = surface.area / surface.area.sum()
    rows = rng.choice(len(chance), size=count, p=chance)
    return {
        "centre": surface.centre[rows].astype("float32"),
        "normal": surface.normal[rows].astype("float32"),
        "pressure": surface.pressure[rows].astype("float32"),
        "friction": surface.friction[rows].astype("float32"),
        "total_area": np.float32(surface.area.sum()),
    }
