import numpy as np
import pytest
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from aero_copilot.surface import REFERENCE_AREA, drag_and_lift, from_polydata, sample_points


def make_box(pressure_on_front=0.0, stress=(0.0, 0.0, 0.0), inside_out=False):
    """A 2 x 1 x 1 m box, with pressure on the face that meets the wind."""
    box = vtk.vtkCubeSource()
    box.SetXLength(2)
    box.Update()
    mesh = box.GetOutput()
    if inside_out:
        flip = vtk.vtkReverseSense()
        flip.SetInputData(mesh)
        flip.Update()
        mesh = flip.GetOutput()
    faces = from_centres(mesh)
    pressure = np.where(faces[:, 0] < -0.9, pressure_on_front, 0.0)
    for name, values in [
        ("static(p)_coeffMean", pressure),
        ("wallShearStressMean", np.tile(stress, (6, 1)).astype(float)),
    ]:
        array = numpy_to_vtk(values, deep=True)
        array.SetName(name)
        mesh.GetCellData().AddArray(array)
    return from_polydata(mesh)


def from_centres(mesh):
    return np.array([
        np.mean([mesh.GetPoint(mesh.GetCell(i).GetPointId(k)) for k in range(4)], axis=0)
        for i in range(mesh.GetNumberOfCells())
    ])


@pytest.mark.parametrize("inside_out", [False, True])
def test_pressure_on_the_front_makes_drag(inside_out):
    # A pressure coefficient of 1 on a 1 m² front face
    drag, lift = drag_and_lift(make_box(pressure_on_front=1.0, inside_out=inside_out))
    assert drag == pytest.approx(1 / REFERENCE_AREA)
    assert lift == pytest.approx(0)


def test_friction_makes_drag():
    # The box has 10 m² of skin; the solver stores a rearward rub as a negative number
    drag, _ = drag_and_lift(make_box(stress=(-0.01, 0, 0)))
    assert drag == pytest.approx(10 * 0.02 / REFERENCE_AREA)


def test_even_pressure_cancels_out():
    box = make_box()
    box.pressure[:] = 3.0
    assert drag_and_lift(box) == pytest.approx((0, 0))


def test_points_cover_the_surface_evenly():
    points = sample_points(make_box(), 20_000, np.random.default_rng(0))
    # The two end faces hold 2 of the 10 m² of skin
    on_ends = np.mean(np.abs(points["normal"][:, 0]) > 0.5)
    assert on_ends == pytest.approx(0.2, abs=0.02)
