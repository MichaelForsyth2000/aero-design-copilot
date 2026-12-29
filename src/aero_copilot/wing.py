"""Our own wing, and the mesh of the air around it.

The wing has roughly the proportions of a short-haul airliner's: 34 metres from tip to tip.
Only half is simulated, beside a mirror. The mesh is worked out by formula, not by a mesh
program, so a small change to the wing moves every point a little and changes nothing else.
That matters when comparing two designs whose drag is nearly the same.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy

from aero_copilot.su2 import simulate

HALF_SPAN = 17.0  # metres
FAR = 170.0  # how far the simulated air reaches from the wing, in metres
SPEED = 0.78  # as a fraction of the speed of sound
BUNCH = 0.5  # how much closer together the cells are at the front and back edges
LIFT = 0.5  # every design has to carry the same load
FIRST = 0.0025  # height of the first cell on the default mesh, in unfolded chords

# A second way for SU2 to work out the flow, to check that the answer does not depend on the first
ROE = {
    "CONV_NUM_METHOD_FLOW": "ROE",
    "MUSCL_FLOW": "YES",
    "SLOPE_LIMITER_FLOW": "VAN_ALBADA_EDGE",
    "NUM_METHOD_GRAD": "GREEN_GAUSS",
}


@dataclass(frozen=True)
class Wing:
    root_chord: float = 5.5  # front edge to back edge where the wing meets the body, metres
    taper: float = 0.3  # tip chord as a fraction of the root chord
    sweep: float = 25.0  # degrees, measured a quarter of the way back
    thickness: float = 0.12  # as a fraction of the chord
    camber: float = 0.02  # how curved the section is, as a fraction of the chord
    rear_camber: float = 0.0  # extra curve towards the back edge, as a fraction of the chord
    rear_thickness: float = 0.0  # above zero moves the thickness back, with the same maximum
    twist: tuple = (0.0, 0.0, 0.0, 0.0)  # degrees nose up, evenly spaced from root to tip

    @property
    def area(self):
        return HALF_SPAN * self.root_chord * (1 + self.taper) / 2

    def chord(self, y):
        return self.root_chord * (1 - (1 - self.taper) * np.clip(y / HALF_SPAN, 0, 1))

    def twist_at(self, y):
        places = np.linspace(0, HALF_SPAN, len(self.twist))
        return PchipInterpolator(places, self.twist)(np.clip(y, 0, HALF_SPAN))


@dataclass(frozen=True)
class Size:
    """How many cells the mesh has in each direction."""

    chord: int = 48  # front edge to back edge, on each side
    wake: int = 24  # behind the wing
    away: int = 32  # from the surface to the far edge
    span: int = 24  # root to tip
    beyond: int = 12  # tip to the far edge

    def scaled(self, factor):
        return Size(*(round(n * factor) for n in vars(self).values()))


def half_thickness(x, rear):
    """Half the thickness along a section, as a fraction of its chord, for a thickness of 1."""
    basic = 5 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    return basic + rear * x**2 * (1 - x)


def section(x, wing, thinner=1.0):
    """Heights of the upper and lower side of the wing section, for a chord of 1.

    The plain wing has a standard section (NACA 2412, with a sharp back edge). thinner squashes it.
    """
    fine = np.linspace(0, 1, 2001)
    same = half_thickness(fine, 0).max() / half_thickness(fine, wing.rear_thickness).max()
    half = wing.thickness * thinner * same * half_thickness(x, wing.rear_thickness)
    front, rear = wing.camber / 0.16 * (0.8 * x - x**2), wing.camber / 0.36 * (0.2 + 0.8 * x - x**2)
    middle = np.where(x < 0.4, front, rear) + wing.rear_camber * x**3 * (1 - x) * 256 / 27
    return middle + half, middle - half


def stretch(n, total, first):
    """n steps adding up to total. Each is longer than the last, and the first is about this long."""
    if first * n >= total:
        return np.linspace(0, total, n + 1)
    low, high = 1e-9, 50.0
    for _ in range(100):
        rate = (low + high) / 2
        if total * np.expm1(rate / n) / np.expm1(rate) > first:
            low = rate
        else:
            high = rate
    return total * np.expm1(rate * np.arange(n + 1) / n) / np.expm1(rate)


def stations(size):
    """Distances from the root: closer together towards the tip, then spreading out beyond it."""
    t = np.arange(size.span + 1) / size.span
    on_wing = HALF_SPAN * (t + 0.88 * np.sin(np.pi * t) / np.pi)
    outside = HALF_SPAN + stretch(size.beyond, FAR, on_wing[-1] - on_wing[-2])
    return np.concatenate([on_wing, outside[1:]])


def unfold(points, ease):
    """Unfold the plane around zero, so that a loop round the front edge becomes a flat line.

    This is a square root. ease keeps the cells from becoming tiny where the front edge is sharp.
    """
    angle = np.unwrap(np.angle(points))
    distance = np.abs(points)
    return (np.sqrt(ease**2 + 8 * distance) - ease) / 2 * np.exp(0.5j * (angle - angle[-1]))


def fold(points, ease):
    """The way back from unfold."""
    distance = np.abs(points)
    return points**2 / 2 * (1 + ease / np.maximum(distance, 1e-12))


def slice_mesh(size, chord, wing, thinner=1.0):
    """The mesh around one section with a chord of 1, as x and z arrays shaped (around, away).

    Unfolding the plane around a point just inside the front edge turns the section into a gentle
    bump on a flat line, where a mesh is easy to draw. Folding it back gives the real mesh.
    thinner squashes the section: 1 is full thickness, 0 the empty sheet beyond the tip.
    """
    pivot = 0.55 * (wing.thickness * thinner) ** 2
    ease = 0.25 * (1 - thinner)
    x = (1 - np.cos(np.linspace(0, np.pi, 4001))) / 2
    upper, lower = section(x, wing, thinner)
    # Once round the section, from the back edge along the bottom and home over the top
    loop = np.concatenate([(x + 1j * lower)[::-1], (x + 1j * upper)[1:]]) - pivot

    far = np.sqrt(2 * FAR / chord)
    end = unfold(np.array([1 - pivot + 0j]), ease)[0].real
    t = np.arange(size.chord + 1) / size.chord
    on_wing = end * (t - BUNCH * np.sin(2 * np.pi * t) / (2 * np.pi))
    behind = end + stretch(size.wake, far - end, on_wing[-1] - on_wing[-2])
    places = np.concatenate([on_wing, behind[1:]])
    across = np.concatenate([-places[:0:-1], places])

    if thinner:
        surface = unfold(loop, ease)
        bump = np.interp(across, surface.real, surface.imag, left=0, right=0)
    else:  # both sides are the same points
        surface = unfold(x + 1j * upper, ease)
        top = np.interp(places, surface.real, surface.imag, right=0)
        bump = np.concatenate([-top[:0:-1], top])

    away = stretch(size.away, 1, FIRST * 32 / size.away / far)
    air = fold(across[:, None] + 1j * (bump[:, None] + away * (far - bump[:, None])), ease)
    return air.real + pivot, air.imag


def along_the_span(wing, ys):
    """At each distance from the root: chord, thinning, middle of the turn, and twist in radians."""
    chords = wing.chord(ys)
    # The tip is rounded: over the last stretch the section thins to nothing along an ellipse
    cap = wing.thickness * wing.chord(HALF_SPAN)
    thinner = np.sqrt(np.clip(1 - np.clip((ys - HALF_SPAN + cap) / cap, 0, 1) ** 2, 0, 1))
    # Well beyond the tip, sweep and twist fade away
    past = np.clip(ys - HALF_SPAN, 0, None)
    quarter = np.tan(np.radians(wing.sweep)) * (np.minimum(ys, HALF_SPAN) + 5 * np.tanh(past / 5))
    twist = np.radians(wing.twist_at(ys)) * np.exp(-((past / 5) ** 2))
    return chords, thinner, quarter, twist


def surface(wing, ys, steps=60):
    """The wing's own surface: a loop of points at each distance from the root, in metres.

    Each loop runs from the back edge along the top to the front edge, and home along the bottom.
    """
    x = (1 - np.cos(np.linspace(0, np.pi, steps + 1))) / 2
    loops = []
    for y, chord, thinner, quarter, twist in zip(ys, *along_the_span(wing, ys)):
        upper, lower = section(x, wing, thinner)
        across = (np.concatenate([x[::-1], x[1:]]) - 0.25) * chord
        height = np.concatenate([upper[::-1], lower[1:]]) * chord
        turned = [across * np.cos(twist) + height * np.sin(twist) + quarter, np.full(len(across), y),
                  height * np.cos(twist) - across * np.sin(twist)]  # fmt: skip
        loops.append(np.stack(turned, axis=1))
    return np.array(loops)


def build(wing, size=Size()):
    """Every point of the mesh, as an array shaped (outwards, around, away, xyz)."""
    ys = stations(size)
    chords, thinner, quarter, twist = along_the_span(wing, ys)
    points = np.empty((len(ys), 2 * (size.chord + size.wake) + 1, size.away + 1, 3))
    for k, (y, chord) in enumerate(zip(ys, chords)):
        x, z = slice_mesh(size, chord, wing, thinner[k])
        x, z = (x - 0.25) * chord, z * chord
        # Turn the section about its quarter point, and the air around it less and less
        angle = twist[k] * np.exp(-(x**2 + z**2) / (2 * wing.root_chord) ** 2)
        points[k, :, :, 0] = x * np.cos(angle) + z * np.sin(angle) + quarter[k]
        points[k, :, :, 1] = y
        points[k, :, :, 2] = z * np.cos(angle) - x * np.sin(angle)
    return points


def number_points(size):
    """The number of every point. Where the two sides of the mesh meet, they share points."""
    outwards, around, away = size.span + size.beyond + 1, 2 * (size.chord + size.wake) + 1, size.away + 1
    numbers = np.arange(outwards * around * away).reshape(outwards, around, away)
    middle = size.chord + size.wake
    mirror = numbers[:, ::-1, 0].copy()
    numbers[:, : size.wake + 1, 0] = mirror[:, : size.wake + 1]  # the wake
    numbers[size.span :, :middle, 0] = mirror[size.span :, :middle]  # beyond the tip
    kept, numbers = np.unique(numbers, return_inverse=True)
    return kept, numbers.reshape(outwards, around, away)


def cells(numbers):
    """The eight corners of every brick in the mesh."""
    n = numbers
    bricks = np.stack(
        [n[1:, :-1, :-1], n[1:, 1:, :-1], n[1:, 1:, 1:], n[1:, :-1, 1:],
         n[:-1, :-1, :-1], n[:-1, 1:, :-1], n[:-1, 1:, 1:], n[:-1, :-1, 1:]], axis=-1)  # fmt: skip
    return bricks.reshape(-1, 8)


def faces(sheet):
    """The four corners of each face in a sheet of point numbers."""
    corners = [sheet[:-1, :-1], sheet[1:, :-1], sheet[1:, 1:], sheet[:-1, 1:]]
    return np.stack(corners, axis=-1).reshape(-1, 4)


def save_mesh(path, wing, size=Size()):
    """Write the mesh in SU2's format. Returns how many points it has."""
    points = build(wing, size).reshape(-1, 3)
    kept, numbers = number_points(size)
    on_wing = slice(size.wake, size.wake + 2 * size.chord + 1)
    edges = {
        "wing": faces(numbers[: size.span + 1, on_wing, 0]),
        "mirror": faces(numbers[0]),
        "far": np.concatenate(
            [faces(numbers[:, :, -1]), faces(numbers[-1]), faces(numbers[:, 0]), faces(numbers[:, -1])]
        ),
    }
    bricks = cells(numbers)
    with open(path, "w") as file:
        file.write(f"NDIME= 3\nNELEM= {len(bricks)}\n")
        np.savetxt(file, np.insert(bricks, 0, 12, axis=1), fmt="%d")  # 12 means a brick
        file.write(f"NPOIN= {len(kept)}\n")
        np.savetxt(file, points[kept], fmt="%.15g")
        file.write(f"NMARK= {len(edges)}\n")
        for name, corners in edges.items():
            file.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {len(corners)}\n")
            np.savetxt(file, np.insert(corners, 0, 9, axis=1), fmt="%d")  # 9 means four corners
    return len(kept)


def refine(flow, old, new):
    """Flow known at every point of one mesh, estimated at every point of a finer or coarser one."""
    for axis, parts in enumerate([("span", "beyond"), ("wake", "chord", "chord", "wake"), ("away",)]):
        # The same fraction of the way along each part of the mesh is roughly the same place
        ends = [np.concatenate([[0], np.cumsum([getattr(size, part) for part in parts])]) for size in (old, new)]
        places = np.interp(np.arange(ends[1][-1] + 1), ends[1], ends[0])
        below = np.minimum(places.astype(int), flow.shape[axis] - 2)
        part = np.expand_dims(places - below, [other for other in range(flow.ndim) if other != axis])
        flow = np.take(flow, below, axis) * (1 - part) + np.take(flow, below + 1, axis) * part
    return flow


def start_from(folder, earlier, old, new):
    """Write the end of an earlier simulation as the start of this one. Returns its angle."""
    lines = (Path(earlier) / "restart.csv").read_text().splitlines()
    flow = np.array([line.split(",") for line in lines[1:]], float)[:, 4:]
    flow = refine(flow[number_points(old)[1]], old, new)
    kept, _ = number_points(new)
    rows = np.column_stack([np.arange(len(kept)), np.zeros((len(kept), 3)), flow.reshape(-1, 5)[kept]])
    np.savetxt(folder / "solution.csv", rows, "%d" + ", %.12e" * 8, header=lines[0], comments="")
    return read_about(earlier)["AOA"]


def read_about(folder):
    """The numbers SU2 saves beside a finished flow, such as the angle of the wing."""
    lines = (Path(folder) / "flow.meta").read_text().splitlines()
    return {name: float(value) for name, value in (line.split("=") for line in lines)}


class Flight(NamedTuple):
    drag: float  # in counts of 0.0001
    lift_centre: float  # where the lift acts, as a fraction of the way from root to tip


def flight_settings(wing):
    """SU2's settings for one of our wings, at the lift it has to carry."""
    return {
        "MESH_FILENAME": "mesh.su2",
        "MACH_NUMBER": SPEED,
        "FIXED_CL_MODE": "YES",
        "TARGET_CL": LIFT,
        "DCL_DALPHA": 0.1,
        "UPDATE_AOA_ITER_LIMIT": 20,
        "ITER_DCL_DALPHA": 0,
        "CONV_RESIDUAL_MINVAL": -12,  # keep going, because the first quiet spell is often too soon
        # These suit our long thin cells better than the settings from SU2's example
        "MGLEVEL": 0,
        "CFL_NUMBER": 10.0,
        "CFL_ADAPT_PARAM": "( 0.5, 1.2, 10.0, 1000.0 )",
        "LINEAR_SOLVER_ERROR": 0.01,
        "OUTPUT_FILES": "( SURFACE_PARAVIEW, RESTART_ASCII )",
        "SOLUTION_FILENAME": "solution",
        "READ_BINARY_RESTART": "NO",
        "REF_AREA": wing.area,
        "REF_LENGTH": wing.area / HALF_SPAN,
        "MARKER_EULER": "( wing )",
        "MARKER_MONITORING": "( wing )",
        "MARKER_PLOTTING": "( wing )",
        "MARKER_FAR": "( far )",
        "MARKER_SYM": "( mirror )",
    }


def fly(folder, wing, size=Size(), cores=4, start=None, method=None):
    """Simulate a wing at the lift it has to carry.

    SU2 tilts the wing a little at a time until the lift is right, then settles. That is much
    quicker from the end of a similar simulation: start is its folder and the size of its mesh.
    method changes SU2's settings.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_mesh(folder / "mesh.su2", wing, size)
    settings = flight_settings(wing) | (method or {})
    for attempt in range(4):
        angle = start_from(folder, *start, size) if start else 2.0  # degrees, only a first guess
        settings |= {"AOA": angle, "RESTART_SOL": "YES" if start else "NO", "ITER": 160 if start else 250}
        end = simulate(folder, settings, cores).iloc[-20:]
        wobble = 1e4 * (end["drag"].max() - end["drag"].min())
        if abs(end["lift"] - LIFT).max() < 0.0003 and wobble < 0.2:
            drag, lift, bending = end[["drag", "lift", "bending"]].iloc[-1]
            return Flight(1e4 * drag, abs(bending) * settings["REF_LENGTH"] / lift / HALF_SPAN)
        start = (folder, size)  # not settled yet, so carry on from here
    raise RuntimeError(f"The simulation in {folder} did not settle")


def surface_grid(wing, size=Size()):
    """The wing's surface as the mesh has it, shaped (outwards, around, xyz)."""
    around = slice(size.wake, size.wake + 2 * size.chord + 1)
    return build(wing, size)[: size.span + 1, around, 0]


def pressure_on(grid, simulated):
    """The simulated pressure coefficient at every point of a surface grid.

    SU2 writes the points in its own order, so each one is found again by its place.
    """
    places = vtk_to_numpy(simulated.GetPoints().GetData())
    pressure = vtk_to_numpy(simulated.GetPointData().GetArray("Pressure_Coefficient"))
    gaps, nearest = cKDTree(places).query(grid)
    if gaps.max() > 0.002:  # metres
        raise ValueError(f"this simulation is of another wing: {1000 * gaps.max():.0f} mm away")
    return pressure[nearest]
