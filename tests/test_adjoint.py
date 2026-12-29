import numpy as np
import pytest

from aero_copilot import adjoint
from aero_copilot.wing import Size, build, number_points
from aero_copilot.wing_search import LIMITS, NAMES, to_wing

SMALL = Size(chord=8, wake=4, away=6, span=5, beyond=3)
DESIGN = {name: low + 0.4 * (high - low) for name, (low, high) in LIMITS.items()}


def test_mesh_moves_match_a_real_change():
    kept, _ = number_points(SMALL)
    changed = DESIGN | {"twist_tip": DESIGN["twist_tip"] + 0.05}
    moved = build(to_wing(changed), SMALL) - build(to_wing(DESIGN), SMALL)
    expected = moved.reshape(-1, 3)[kept]
    np.testing.assert_allclose(0.05 * adjoint.mesh_moves(DESIGN, SMALL, "twist_tip"), expected, atol=1e-4)


def test_slopes_match_a_made_up_flow(tmp_path, monkeypatch):
    """Pretend drag and lift depend on the mesh and the angle in a simple, known way."""
    kept, _ = number_points(SMALL)
    random = np.random.default_rng(0)
    pull = {target: 1e-5 * random.normal(size=(len(kept), 3)) for target in ["DRAG", "LIFT"]}
    # Per degree. SU2 leaves out the part that comes from turning the directions of drag and lift
    tilt = {"DRAG": 0.0111 - np.radians(0.5), "LIFT": 0.127 + np.radians(0.016)}
    monkeypatch.setattr(adjoint, "point_slopes", lambda folder, wing, target: (pull[target], tilt[target]))
    columns = '"Inner_Iter", "rms[Rho]", "CD", "CL", "CMx"'
    (tmp_path / "history.csv").write_text(f"{columns}\n0, -9, 0.016, 0.5, 0.2\n")

    def drag(design):
        points = build(to_wing(design), SMALL).reshape(-1, 3)[kept]
        angle = -(pull["LIFT"] * points).sum() / 0.127  # keeps the lift the same
        return 1e4 * ((pull["DRAG"] * points).sum() + 0.0111 * angle)

    found = adjoint.drag_slopes(tmp_path, DESIGN, SMALL)
    for name in NAMES:
        step = 0.001 * (LIMITS[name][1] - LIMITS[name][0])
        ends = [drag(DESIGN | {name: DESIGN[name] + way * step}) for way in (-1, 1)]
        assert found[name] == pytest.approx((ends[1] - ends[0]) / (2 * step), rel=0.01, abs=0.001)


def test_an_unsettled_adjoint_is_refused(tmp_path, monkeypatch):
    for name in ["mesh.su2", "restart.csv"]:
        (tmp_path / name).write_text("")
    (tmp_path / "flow.meta").write_text("AOA= 1.5\n")

    def run(folder, settings, cores, program, result):
        assert cores == 1 and settings["AOA"] == 1.5 and settings["FIXED_CL_MODE"] == "NO"
        (folder / "history.csv").write_text('"rms[A_Rho]", "Sens_AoA"\n-4.2, 0.1\n')

    monkeypatch.setattr(adjoint, "run", run)
    with pytest.raises(RuntimeError, match="did not settle"):
        adjoint.point_slopes(tmp_path, to_wing(DESIGN), "DRAG")
