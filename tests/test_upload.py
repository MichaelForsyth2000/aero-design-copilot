from dataclasses import astuple

import numpy as np
import pandas as pd
import pytest
import vtk

from aero_copilot.shape import SIZES, CarShape, build_mesh
from aero_copilot.upload import (
    QUARTER_TURN, UPS, best_way_round, compare_with_body, inside_limits, place, read_file,
    surface_area, tidy, to_metres, to_polydata,
)

CAR = CarShape(1000, 280, 400, 200, 160, 120)


def as_stl(vertices, triangles, folder):
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(folder / "shape.stl"))
    writer.SetInputData(to_polydata(vertices, triangles))
    writer.SetFileTypeToBinary()
    writer.Write()
    return (folder / "shape.stl").read_bytes()


def load(name, data):
    vertices, shrunk = to_metres(read_file(name, data)[0])
    vertices, triangles = tidy(vertices, read_file(name, data)[1])
    return place(vertices, *best_way_round(vertices, triangles)), triangles, shrunk


@pytest.mark.parametrize("up, turns, unit", [(0, 0, 1), (2, 3, 1000), (5, 1, 1000)])
def test_car_is_recognised_whichever_way_it_was_drawn(tmp_path, up, turns, unit):
    vertices, triangles = build_mesh(CAR)
    drawn = vertices @ np.array(UPS[up]) @ np.linalg.matrix_power(QUARTER_TURN, turns) * unit
    shape, gap, matches = compare_with_body(*load("car.STL", as_stl(drawn, triangles, tmp_path))[:2])
    assert matches
    assert gap < 0.5
    assert astuple(shape) == pytest.approx(astuple(CAR), abs=2)


def test_step_file_is_read_and_a_ball_is_not_a_car(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.addSphere(0, 0, 0, 300)
    gmsh.model.occ.synchronize()
    gmsh.write(str(tmp_path / "ball.step"))
    gmsh.finalize()
    vertices, triangles, shrunk = load("ball.step", (tmp_path / "ball.step").read_bytes())
    assert not shrunk
    assert surface_area(vertices, triangles) == pytest.approx(4 * np.pi * 0.3**2, rel=0.02)
    _, gap, matches = compare_with_body(vertices, triangles)
    assert gap > 50 and not matches


def test_car_with_its_tail_missing_does_not_match():
    vertices, triangles = build_mesh(CAR)
    x = vertices[triangles][:, :, 0]
    sides = triangles[(x.min(axis=1) > -0.6) | (x.max(axis=1) < -0.4)][::2]
    assert not compare_with_body(vertices, sides)[2]


def test_full_size_car_is_shrunk():
    vertices, shrunk = to_metres(build_mesh(CAR)[0] * 4.6)
    assert shrunk and np.ptp(vertices, axis=0).max() == pytest.approx(1)


def test_detailed_file_keeps_its_shape_with_fewer_triangles():
    vertices, triangles = build_mesh(CAR, nose_steps=40, body_steps=300, side_steps=60)
    simple = tidy(vertices, triangles)
    assert len(simple[1]) < len(triangles) / 2
    assert surface_area(*simple) == pytest.approx(surface_area(vertices, triangles), rel=0.01)


def test_inside_out_file_is_turned_the_right_way():
    vertices, triangles = build_mesh(CAR)
    vertices, triangles = tidy(vertices, triangles[:, ::-1])
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    assert (a * np.cross(b, c)).sum() > 0


@pytest.mark.parametrize("name", ["junk.stl", "junk.step", "car.obj"])
def test_unreadable_files_are_refused(name):
    with pytest.raises(ValueError):
        read_file(name, b"not a shape")


def test_sizes_outside_the_simulated_cars_are_noticed():
    limits = pd.DataFrame([[900] + [1] * 5, [1100] + [999] * 5], ["min", "max"], SIZES)
    assert inside_limits(CAR, limits)
    assert not inside_limits(CarShape(1200, 280, 400, 200, 160, 120), limits)
