import numpy as np
import pytest
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from aero_copilot import su2

HISTORY = '''"Time_Iter","Outer_Iter","Inner_Iter",    "rms[Rho]"    ,       "CD"       ,       "CL"       ,       "CMx"
          0,           0,           0,      -2.5,       0.09,        0.1,      0.2
          0,           0,           1,      -9.1,     0.0121,     0.2869,      0.5
'''


def test_settings_can_be_changed_for_one_run(tmp_path):
    su2.write_settings(tmp_path, {"MACH_NUMBER": 0.5, "ITER": 10})
    lines = (tmp_path / "run.cfg").read_text().splitlines()
    assert "MACH_NUMBER= 0.5" in lines
    assert "ITER= 10" in lines and "ITER= 400" not in lines


def test_docker_is_used_only_when_su2_is_not_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(su2.shutil, "which", lambda program: None)
    line = su2.command(tmp_path, 6)
    assert line[0] == "docker" and f"{tmp_path.resolve()}:/work" in line
    monkeypatch.setattr(su2.shutil, "which", lambda program: "/usr/bin/SU2_CFD")
    assert su2.command(tmp_path, 6) == ["mpirun", "-n", "6", "SU2_CFD", "run.cfg"]
    assert su2.command(tmp_path, 1, "SU2_CFD_AD") == ["SU2_CFD_AD", "run.cfg"]


def test_history_is_read(tmp_path):
    (tmp_path / "history.csv").write_text(HISTORY)
    last = su2.read_history(tmp_path / "history.csv").iloc[-1]
    assert last.to_dict() == {"iteration": 1, "leftover": -9.1, "lift": 0.2869, "drag": 0.0121, "bending": 0.5}


def test_a_failed_run_shows_the_end_of_the_log(tmp_path, monkeypatch):
    (tmp_path / "surface_flow.vtu").write_text("left over from an earlier run")
    monkeypatch.setattr(su2, "command", lambda *args: ["sh", "-c", "echo no such mesh; exit 1"])
    with pytest.raises(RuntimeError, match="no such mesh"):
        su2.simulate(tmp_path, {})


def test_slice_separates_the_upper_and_lower_side():
    """A flat, tilted ring of a wing: pressure -1 on top and 0.5 underneath."""
    chord, thick = np.linspace(0, 2, 21), 0.1
    corners, values = [], []
    for height, pressure in [(thick, -1.0), (-thick, 0.5)]:
        for y in [0.0, 1.0]:
            z = height * np.sin(np.pi * chord / 2) - 0.2 * chord  # nose up
            corners += list(np.stack([chord, np.full(21, y), z], axis=1))
            values += [pressure] * 21
    points, wing = vtk.vtkPoints(), vtk.vtkUnstructuredGrid()
    points.SetData(numpy_to_vtk(np.array(corners), deep=True))
    wing.SetPoints(points)
    for side in [0, 42]:
        for i in range(20):
            a = side + i
            for ids in [(a, a + 1, a + 21), (a + 1, a + 22, a + 21)]:
                wing.InsertNextCell(vtk.VTK_TRIANGLE, 3, ids)
    data = numpy_to_vtk(np.array(values), deep=True)
    data.SetName("Pressure_Coefficient")
    wing.GetPointData().AddArray(data)

    rows = su2.slice_wing(wing, 0.5)
    middle = [0.2, 0.5, 0.8]
    np.testing.assert_allclose(su2.pressure_at(rows, middle, upper=True), -1)
    np.testing.assert_allclose(su2.pressure_at(rows, middle, upper=False), 0.5)
    with pytest.raises(ValueError):
        su2.slice_wing(wing, 5)
