import numpy as np
import pandas as pd
import pytest

from aero_copilot.export import save_car
from aero_copilot.optimise import lowest_drag, volume, with_angles
from aero_copilot.shape import SIZES, CarShape, build_mesh
from aero_copilot.upload import compare_with_body, place, read_file

CAR = CarShape(1000, 280, 400, 200, 160, 120)
LIMITS = pd.DataFrame(
    [[800, 250, 300, 160, 75, 26], [1200, 315, 500, 240, 246, 216]], ["min", "max"], SIZES
)


def as_row(shape):
    return with_angles(pd.DataFrame([[getattr(shape, size) for size in SIZES]], columns=SIZES))


def test_volume_matches_the_mesh():
    vertices, triangles = build_mesh(CAR, nose_steps=200)
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    litres = (a * np.cross(b, c)).sum() / 6 * 1000
    assert volume(as_row(CAR)).iloc[0] == pytest.approx(litres, rel=1e-4)


class Ordinary:
    """Says every shape is unusual once its nose is rounder than 220 mm."""

    def unusual(self, sizes):
        return sizes["nose_diameter"].to_numpy() > 220


def drag(sizes):
    """Made-up drag: narrow cars, round noses and a 12 degree slope are best."""
    middle = sizes["width"] / 1000 - sizes["nose_diameter"] / 1000 + (sizes["slant_angle"] / 12 - 1) ** 2
    middle = middle.to_numpy()
    return middle, middle - 0.1, middle + 0.1


def test_search_finds_the_best_car_that_keeps_the_rules():
    space = volume(as_row(CAR)).iloc[0]
    found = lowest_drag(drag, LIMITS, space, Ordinary())
    assert volume(found).iloc[0] >= space
    assert found["slant_angle"].iloc[0] == pytest.approx(12, abs=0.5)
    assert 215 < found["nose_diameter"].iloc[0] <= 220
    assert found["width"].iloc[0] < 330  # as narrow as it can be when long and tall
    assert (found[SIZES] >= LIMITS.loc["min"]).all(axis=None)
    assert (found[SIZES] <= LIMITS.loc["max"]).all(axis=None)


@pytest.mark.parametrize("kind", ["stl", "step"])
def test_saved_car_reads_back_the_same(kind):
    pytest.importorskip("gmsh")
    vertices, triangles = read_file(f"car.{kind}", save_car(CAR, kind))
    assert np.ptp(vertices, axis=0) == pytest.approx([1000, 400, 280], abs=0.5)
    shape, gap, matches = compare_with_body(place(vertices / 1000, 0, 0), triangles)
    assert matches and gap < 2  # the triangles cut the round nose a little short
    assert shape.slant_height == pytest.approx(120, abs=1)
