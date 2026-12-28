import numpy as np
import pytest

from aero_copilot.shape import (
    CarShape, blend_corners, build_mesh, distance_to_surface, sample_mesh,
)

CAR = CarShape(1000, 280, 400, 200, 160, 120)


def test_car_has_the_right_size():
    vertices, _ = build_mesh(CAR)
    assert vertices.min(axis=0) == pytest.approx([-1.0, -0.2, 0.05])
    assert vertices.max(axis=0) == pytest.approx([0.0, 0.2, 0.33])


def test_mesh_has_no_holes():
    _, triangles = build_mesh(CAR)
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    forward = {tuple(edge) for edge in edges.tolist()}
    # In a closed shape, each edge is used once in each direction
    assert len(forward) == len(edges)
    assert all((b, a) in forward for a, b in forward)


def test_triangles_face_outwards():
    vertices, triangles = build_mesh(CAR)
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    volume = (a * np.cross(b, c)).sum() / 6  # negative if the car were inside out
    box = 1.0 * 0.28 * 0.4
    wedge = 0.16 * 0.12 / 2 * 0.4
    assert 0.9 * (box - wedge) < volume < box - wedge


def test_mesh_matches_the_exact_shape():
    vertices, triangles = build_mesh(CAR)
    points, normals = sample_mesh(vertices, triangles, 5000, np.random.default_rng(0))
    assert distance_to_surface(CAR, points).max() < 0.5  # mm
    assert np.linalg.norm(normals, axis=1) == pytest.approx(1)


def test_rear_slope_angle():
    assert CarShape(1000, 280, 400, 200, 100, 100).slant_angle == pytest.approx(45)


@pytest.mark.parametrize(
    "sizes",
    [
        (0, 280, 400, 200, 160, 120),
        (1000, 280, 400, 300, 160, 120),
        (1000, 280, 400, 200, 160, 280),
        (1000, 280, 400, 200, 950, 120),
    ],
)
def test_impossible_cars_are_refused(sizes):
    with pytest.raises(ValueError):
        CarShape(*sizes)


def test_blending_smooths_the_nose_but_keeps_sharp_edges():
    vertices, triangles = build_mesh(CAR)
    corners = vertices[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    backwards = np.repeat(normal[:, 0] / np.linalg.norm(normal, axis=1), 3)
    blended = blend_corners(backwards, vertices, triangles)
    tail = backwards > 0.999
    np.testing.assert_allclose(blended[tail], 1)  # the tail meets the sides at a sharp edge
    place = triangles.ravel()
    nose_top = (np.abs(normal[:, 1]) < 1e-12) & (normal[:, 2] > 0) & (normal[:, 0] < 0)
    rows = np.repeat(nose_top, 3)
    before = max(np.ptp(backwards[rows & (place == v)]) for v in set(place[rows]))
    after = max(np.ptp(blended[rows & (place == v)]) for v in set(place[rows]))
    assert after < before / 3
