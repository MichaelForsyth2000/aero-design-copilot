"""Build a 3D car from six slider values.

Positions match the simulations: metres, nose at x = -length, tail at x = 0,
floor of the car 5 cm above the road, z upwards.
"""

from dataclasses import astuple, dataclass, fields

import numpy as np
from scipy.sparse import csr_array

GROUND_GAP = 0.05


@dataclass(frozen=True)
class CarShape:
    """All sizes in mm, named as in cars.load_cars()."""

    length: float
    height: float
    width: float
    nose_diameter: float  # roundness of the front edges
    slant_length: float  # how far the rear slope reaches along the car
    slant_height: float  # how far the rear slope drops

    def __post_init__(self):
        if min(astuple(self)) <= 0:
            raise ValueError("every size must be above zero")
        if self.nose_diameter >= min(self.height, self.width):
            raise ValueError("the nose is too round for this height and width")
        if self.slant_height >= self.height:
            raise ValueError("the rear slope drops lower than the floor")
        if self.slant_length + self.nose_diameter / 2 >= self.length:
            raise ValueError("the rear slope runs into the nose")

    @property
    def slant_angle(self):
        return np.degrees(np.arctan2(self.slant_height, self.slant_length))


SIZES = [field.name for field in fields(CarShape)]


def build_mesh(shape, nose_steps=16, body_steps=24, side_steps=12):
    """Return corner positions (n, 3) and triangles (m, 3) that face outwards.

    The car is a row of rectangular slices joined together, closed at both ends.
    """
    length, height, width, diameter, slant_length, slant_height = (
        value / 1000 for value in astuple(shape)
    )
    radius = diameter / 2
    slant_start = length - slant_length

    # Distance of each slice from the nose, packed closely where the nose curves
    curve = radius * (1 - np.cos(np.linspace(0, np.pi / 2, nose_steps)))
    body = np.linspace(radius, slant_start, body_steps)[1:]
    slope = np.linspace(slant_start, length, body_steps // 2)[1:]
    x = np.concatenate([curve, body, slope])

    # The rounded nose pulls all four sides in by the same amount
    inset = radius - np.sqrt(radius**2 - np.clip(radius - x, 0, None) ** 2)
    half = width / 2 - inset
    low = inset
    drop = np.clip(x - slant_start, 0, None) * slant_height / slant_length
    high = height - inset - drop

    # Walk once around each slice: along the floor, up, back along the roof, down
    t = np.arange(side_steps) / side_steps
    zero, one = np.zeros(side_steps), np.ones(side_steps)
    across = np.concatenate([t, one, 1 - t, zero]) * 2 - 1
    up = np.concatenate([zero, t, one, 1 - t])
    around = len(across)
    vertices = np.stack(
        [
            np.repeat(x - length, around),
            (half[:, None] * across).ravel(),
            (GROUND_GAP + low[:, None] + (high - low)[:, None] * up).ravel(),
        ],
        axis=1,
    )

    here = np.arange(around)
    after = np.roll(here, -1)
    triangles = []
    for i in range(len(x) - 1):
        a, b = here + i * around, after + i * around
        c, d = a + around, b + around
        triangles += [np.stack([a, b, c], axis=1), np.stack([b, d, c], axis=1)]

    # Close the nose and the tail with a fan of triangles from a middle point
    for slice_start, order in [(0, (0, 2, 1)), (len(x) - 1, (0, 1, 2))]:
        ring = slice_start * around + here
        middle = len(vertices)
        vertices = np.vstack([vertices, vertices[ring].mean(axis=0)])
        fan = np.stack([np.full(around, middle), ring, slice_start * around + after], axis=1)
        triangles.append(fan[:, order])
    return vertices, np.concatenate(triangles)


def blend_corners(values, vertices, triangles, sharp=30):
    """Smooth one value per triangle corner across gentle bends, but not across sharp edges.

    Corners at the same place share their average, unless their triangles point more than
    `sharp` degrees apart.
    """
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    normal = np.repeat(normal / np.linalg.norm(normal, axis=1, keepdims=True), 3, axis=0)
    corner = np.arange(triangles.size)
    touches = csr_array((np.ones(triangles.size), (corner, triangles.ravel())))
    here, other = (touches @ touches.T).nonzero()  # every pair of corners at the same place
    gentle = (normal[here] * normal[other]).sum(axis=1) > np.cos(np.radians(sharp))
    here, other = here[gentle], other[gentle]
    return np.bincount(here, values[other]) / np.bincount(here)


def sample_mesh(vertices, triangles, count, rng):
    """Spread points evenly over the car. Returns positions and outward directions."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    cross = np.cross(b - a, c - a)
    size = np.linalg.norm(cross, axis=1)
    rows = rng.choice(len(triangles), size=count, p=size / size.sum())
    u, v = rng.random((2, count, 1))
    outside = u + v > 1
    u, v = np.where(outside, 1 - u, u), np.where(outside, 1 - v, v)
    points = a[rows] + u * (b - a)[rows] + v * (c - a)[rows]
    return points, cross[rows] / size[rows, None]


def distance_to_surface(shape, points):
    """How far each point is from the car's exact surface, in mm."""
    length, height, width, diameter, slant_length, slant_height = astuple(shape)
    radius = diameter / 2
    x = points[:, 0] * 1000 + length
    y = np.abs(points[:, 1]) * 1000
    z = np.abs((points[:, 2] - GROUND_GAP) * 1000 - height / 2)
    from_roof = (points[:, 2] - GROUND_GAP) * 1000 - height

    def rounded(across, half):
        """Distance to a side that curves in at the nose."""
        ahead, over = radius - x, across - (half - radius)
        curved = (ahead > 0) & (over > 0)
        return np.where(curved, np.hypot(ahead, over) - radius, np.maximum(across - half, -x))

    slope = (x - (length - slant_length)) * slant_height + from_roof * slant_length
    slope = slope / np.hypot(slant_length, slant_height)
    return np.abs(np.max([rounded(y, width / 2), rounded(z, height / 2), x - length, slope], axis=0))
