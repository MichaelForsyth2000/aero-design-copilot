import numpy as np
import vtk

from aero_copilot.airflow import X, Z, follow, to_grid
from vtk.util.numpy_support import numpy_to_vtk


def test_steady_wind_carries_smoke_in_a_straight_line():
    wind = np.full((len(Z), len(X), 2), [1.0, 0.0])
    path = follow(wind, [[-1.0, 0.3]], steps=11, seconds=0.05)
    np.testing.assert_allclose(path[-1, 0], [-0.5, 0.3], atol=1e-6)


def test_smoke_disappears_at_the_car_and_at_the_edge():
    wind = np.full((len(Z), len(X), 2), [1.0, 0.0])
    wind[:, 300:350] = np.nan  # a wall from x = -0.1
    path = follow(wind, [[-0.5, 0.3], [0.8, 0.3]], steps=21, seconds=0.05)
    assert np.isfinite(path[:5]).all()
    assert np.isnan(path[-1]).all()


def test_velocity_is_read_off_an_uneven_mesh():
    """The made-up mesh has wind that grows with height, so we know every answer."""
    plane = vtk.vtkPlaneSource()
    plane.SetOrigin(-2, 0, 0)
    plane.SetPoint1(2, 0, 0)
    plane.SetPoint2(-2, 0, 1)
    plane.SetResolution(7, 9)
    plane.Update()
    mesh = plane.GetOutput()
    height = np.array([mesh.GetPoint(i)[2] for i in range(mesh.GetNumberOfPoints())])
    wind = numpy_to_vtk(np.stack([height, 0 * height, -height], axis=1), deep=True)
    wind.SetName("UMean")
    mesh.GetPointData().AddArray(wind)
    grid = to_grid(mesh)
    np.testing.assert_allclose(grid[:, 100, 0], Z, atol=1e-5)
    np.testing.assert_allclose(grid[:, 100, 1], -Z, atol=1e-5)
