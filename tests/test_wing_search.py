import numpy as np
import pandas as pd
import pytest

from aero_copilot.export import save_wing
from aero_copilot.wing import HALF_SPAN, Wing, section, surface
from aero_copilot.wing_search import LIMITS, NAMES, allowed, learn, pick, spread_out, to_wing, worth_trying

SHAPED = Wing(twist=(0, -1, -3, -5), camber=0.01, rear_camber=0.01, rear_thickness=0.9)


def pretend_drag(designs):
    """A made-up drag that is lowest in the middle of every limit."""
    low, high = np.array(list(LIMITS.values())).T
    return 90 + 40 * (((designs[NAMES] - low) / (high - low) - 0.5) ** 2).sum(axis=1)


def test_designs_cover_the_limits_and_never_change():
    designs = spread_out(20)
    for name, (low, high) in LIMITS.items():
        assert designs[name].between(low, high).all()
        assert designs[name].max() - designs[name].min() > 0.85 * (high - low)
    pd.testing.assert_frame_equal(designs, spread_out(20))


def test_every_wing_keeps_its_maximum_thickness():
    x = np.linspace(0, 1, 2001)
    for _, design in spread_out(10).iterrows():
        upper, lower = section(x, to_wing(design))
        assert (upper - lower).max() == pytest.approx(0.12, abs=1e-4)
        assert (upper >= lower - 1e-12).all()


def test_the_pick_finds_the_low_point():
    wings = spread_out(40)
    wings["drag"], wings["lift_centre"] = pretend_drag(wings), 0.42 + 0.004 * wings["twist_tip"]
    drag, centre = learn(wings, "drag"), learn(wings, "lift_centre")
    free = pick(drag, centre, 1.0)
    assert pretend_drag(free)[0] < 92
    # With a limit on where the lift acts, the tip has to twist down
    held = pick(drag, centre, 0.40)
    assert held.loc[0, "twist_tip"] == pytest.approx(-5, abs=0.3)


def triangles(contents):
    rows = np.frombuffer(contents[84:], [("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("end", "<u2")])
    return rows["corners"].astype(float)


def volume(corners):
    return np.einsum("ij,ij->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6


def test_stl_is_a_closed_wing_from_tip_to_tip():
    corners = triangles(save_wing(SHAPED, "stl"))
    assert np.ptp(corners[..., 1]) == pytest.approx(2000 * HALF_SPAN)
    places, numbers = np.unique(corners.reshape(-1, 3).round(1), axis=0, return_inverse=True)
    a, b, c = numbers.reshape(-1, 3).T
    edges = np.concatenate([a * len(places) + b, b * len(places) + c, c * len(places) + a])
    back = np.concatenate([b * len(places) + a, c * len(places) + b, a * len(places) + c])
    assert np.array_equal(np.sort(edges), np.sort(back))  # each edge is met by a neighbour's
    assert volume(corners) > 0  # the triangles face outwards


def test_step_has_the_same_shape_as_the_stl(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    (tmp_path / "wing.step").write_bytes(save_wing(SHAPED, "step"))
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(str(tmp_path / "wing.step"))
        gmsh.model.occ.synchronize()
        [solid] = gmsh.model.getEntities(3)
        size = gmsh.model.occ.getMass(*solid)
        faces = [tag for _, tag in gmsh.model.getEntities(2)]
        for point in surface(SHAPED, np.array([5.3, 12.2]), steps=6).reshape(-1, 3) * 1000:
            closest = [gmsh.model.getClosestPoint(2, face, point)[0] for face in faces]
            assert np.linalg.norm(np.array(closest) - point, axis=1).min() < 5  # mm, on a 34 m wing
    finally:
        gmsh.finalize()
    assert size == pytest.approx(volume(triangles(save_wing(SHAPED, "stl"))), rel=0.01)


def test_the_search_beats_a_fixed_batch_of_the_same_size():
    def simulate(designs):
        return designs.assign(drag=pretend_drag(designs), lift_centre=0.42 + 0.004 * designs["twist_tip"])

    seen = simulate(spread_out(8, seed=1))
    while len(seen) < 16:
        seen = pd.concat([seen, simulate(worth_trying(seen, 0.41))], ignore_index=True)
    batch = simulate(spread_out(16, seed=1))
    found, guessed = (allowed(wings, 0.41)["drag"].min() for wings in (seen, batch))
    assert found < 93 < guessed  # the lowest possible is 90
