import numpy as np
import pandas as pd
import pytest
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from aero_copilot import wing as w
from aero_copilot.wing import HALF_SPAN, Size, Wing

SMALL = Size(chord=12, wake=6, away=8, span=8, beyond=4)
WINGS = [Wing(), Wing(twist=(2, 0, -4, -7)), Wing(sweep=35, thickness=0.09, taper=0.2),
         Wing(camber=0.03, rear_camber=0.015, rear_thickness=0.8)]


def volumes(points, bricks):
    """Each brick's volume, from the pyramids between its faces and its middle."""
    corners = points[bricks]
    middle = corners.mean(axis=1)
    total = 0
    for face in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)]:
        side = corners[:, face]
        centre = side.mean(axis=1)
        for a in range(4):
            across = np.cross(side[:, a] - centre, side[:, (a + 1) % 4] - centre)
            total = total + (across * (centre - middle)).sum(axis=1) / 6
    return total


@pytest.mark.parametrize("wing", WINGS)
@pytest.mark.parametrize("size", [SMALL, Size().scaled(0.5)])
def test_no_brick_is_inside_out(wing, size):
    kept, numbers = w.number_points(size)
    points = w.build(wing, size).reshape(-1, 3)[kept]
    assert (volumes(points, w.cells(numbers)) > 0).all()


@pytest.mark.parametrize("wing", WINGS)
def test_shared_points_really_are_in_the_same_place(wing):
    points = w.build(wing, SMALL)
    kept, numbers = w.number_points(SMALL)
    np.testing.assert_allclose(points.reshape(-1, 3)[kept][numbers], points, atol=1e-9)


@pytest.mark.parametrize("wing", WINGS)
def test_the_mesh_starts_on_the_wing(wing):
    size = Size()
    x, z = w.slice_mesh(size, 5.5, wing)
    on_wing = slice(size.wake, size.wake + 2 * size.chord + 1)
    upper, lower = w.section(np.clip(x[on_wing, 0], 0, 1), wing)
    off = np.minimum(abs(z[on_wing, 0] - upper), abs(z[on_wing, 0] - lower))
    assert off.max() < 1e-6


def test_the_mirror_is_flat_and_the_air_reaches_far_enough():
    points = w.build(Wing(twist=(3, 0, 0, 0)), SMALL)
    assert (points[0, :, :, 1] == 0).all()
    assert points[..., 1].max() == pytest.approx(HALF_SPAN + w.FAR)
    assert np.hypot(points[..., 0], points[..., 2])[:, :, -1].min() > 0.9 * w.FAR


def test_twist_turns_the_tip_nose_down():
    size = Size().scaled(0.5)
    points = w.build(Wing(twist=(0, 0, 0, -5)), size)
    station = np.argmin(abs(w.stations(size) - 0.95 * HALF_SPAN))
    nose, tail = points[station, size.wake + size.chord, 0], points[station, size.wake, 0]
    angle = np.degrees(np.arctan2(nose[2] - tail[2], tail[0] - nose[0]))
    assert angle == pytest.approx(Wing(twist=(0, 0, 0, -5)).twist_at(0.95 * HALF_SPAN), abs=0.3)


def test_saved_mesh_is_complete(tmp_path):
    count = w.save_mesh(tmp_path / "mesh.su2", Wing(), SMALL)
    text = (tmp_path / "mesh.su2").read_text()
    bricks = 2 * (12 + 6) * 8 * (8 + 4)
    assert f"NELEM= {bricks}\n" in text and f"NPOIN= {count}\n" in text
    # Every face on the outside is listed once, on the wing, the mirror or the far edge
    _, numbers = w.number_points(SMALL)
    sides = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)]
    every = np.sort(np.concatenate([w.cells(numbers)[:, side] for side in sides]), axis=1)
    _, times = np.unique(every, axis=0, return_counts=True)
    listed = sum(int(line.split("= ")[1]) for line in text.splitlines() if line.startswith("MARKER_ELEMS"))
    assert times.max() == 2 and (times == 1).sum() == listed


def test_a_run_carries_on_until_it_settles(tmp_path, monkeypatch):
    lifts = iter([0.47, 0.5, 0.47, 0.47, 0.47, 0.47])
    starts = []

    def pretend(folder, settings, cores):
        starts.append(settings["RESTART_SOL"])
        return pd.DataFrame({"lift": [next(lifts)] * 30, "drag": [0.0127] * 30, "bending": [1.0] * 30})

    monkeypatch.setattr(w, "simulate", pretend)
    monkeypatch.setattr(w, "start_from", lambda *args: 1.7)
    assert w.fly(tmp_path, Wing(), SMALL).drag == pytest.approx(127)
    assert starts == ["NO", "YES"]
    with pytest.raises(RuntimeError, match="did not settle"):
        w.fly(tmp_path, Wing(), SMALL)


def test_flow_moves_to_a_finer_mesh():
    old, new = Size().scaled(0.5), Size().scaled(0.75)
    before, after = w.build(Wing(), old), w.build(Wing(), new)
    moved = w.refine(before, old, new)
    # The places themselves are a good test: they should land close to the finer mesh's own points
    near = after[:, :, 0]
    assert np.linalg.norm(moved[:, :, 0] - near, axis=-1)[: new.span, new.wake : -new.wake].max() < 0.2
    np.testing.assert_allclose(w.refine(before, old, old), before)


def test_a_simulation_can_start_from_another(tmp_path):
    size = SMALL
    count = len(w.number_points(size)[0])
    flow = np.column_stack([np.arange(count), np.zeros((count, 3)), np.random.default_rng(0).random((count, 5))])
    np.savetxt(tmp_path / "restart.csv", flow, delimiter=", ", header='"PointID","x"', comments="")
    (tmp_path / "flow.meta").write_text("ITER= 250\nAOA= 1.75\n")
    assert w.start_from(tmp_path, tmp_path, size, size) == 1.75
    again = np.loadtxt(tmp_path / "solution.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(again, flow, atol=1e-9)


def test_simulated_pressures_find_their_place_again():
    wing, size = Wing(twist=(0, -1, -2, -3)), SMALL
    grid = w.surface_grid(wing, size)
    order = np.random.default_rng(0).permutation(grid[..., 0].size)
    points, simulated = vtk.vtkPoints(), vtk.vtkUnstructuredGrid()
    points.SetData(numpy_to_vtk(grid.reshape(-1, 3)[order], deep=True))
    simulated.SetPoints(points)
    pressure = numpy_to_vtk(grid[..., 0].ravel()[order], deep=True)  # as high as it is far back
    pressure.SetName("Pressure_Coefficient")
    simulated.GetPointData().AddArray(pressure)
    np.testing.assert_allclose(w.pressure_on(grid, simulated), grid[..., 0], atol=1e-6)
    with pytest.raises(ValueError, match="another wing"):
        w.pressure_on(w.surface_grid(Wing(), size), simulated)
