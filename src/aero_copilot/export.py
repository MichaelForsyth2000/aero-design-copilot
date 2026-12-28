"""Save a car or a wing as an STL file (triangles, for 3D printing) or a STEP file (exact, for CAD)."""

import tempfile
from dataclasses import astuple
from pathlib import Path

import numpy as np

from aero_copilot.shape import build_mesh
from aero_copilot.upload import one_at_a_time
from aero_copilot.wing import HALF_SPAN, surface

FORMATS = {"stl": "model/stl", "step": "model/step"}


def save_car(shape, kind):
    """The contents of the file, with every size in mm."""
    return to_stl(shape) if kind == "stl" else to_step(shape)


def to_stl(shape):
    vertices, triangles = build_mesh(shape, nose_steps=48)
    return stl_file(vertices[triangles] * 1000)


def stl_file(corners):
    """The contents of an STL file with these triangles, given as (triangle, corner, xyz) in mm."""
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    # The binary STL layout: 80 free bytes, a count, then 50 bytes for each triangle
    rows = np.zeros(len(corners), [("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("end", "<u2")])
    rows["normal"] = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    rows["corners"] = corners
    return bytes(80) + np.uint32(len(rows)).tobytes() + rows.tobytes()


def to_step(shape):
    """Cut the car out of two blocks: its outline from the side and its outline from above."""
    import gmsh

    length, height, width, diameter, slant_length, slant_height = map(float, astuple(shape))
    radius = diameter / 2
    with one_at_a_time, tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "car.step"
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            draw = gmsh.model.occ

            def block(half, rest, place, push):
                """An outline with a rounded nose at x = 0, pushed out into a solid."""
                nose = [(0, half - radius), (0, radius - half), (radius, -half)]
                corners = [draw.addPoint(*place(x, y)) for x, y in [*nose, *rest, (radius, half)]]
                top, bottom = (draw.addPoint(*place(radius, y)) for y in [half - radius, radius - half])
                lines = [
                    draw.addLine(corners[0], corners[1]),
                    draw.addCircleArc(corners[1], bottom, corners[2]),
                    *[draw.addLine(a, b) for a, b in zip(corners[2:], corners[3:])],
                    draw.addCircleArc(corners[-1], top, corners[0]),
                ]
                face = draw.addPlaneSurface([draw.addCurveLoop(lines)])
                return [part for part in draw.extrude([(2, face)], *push) if part[0] == 3]

            tall, wide = height / 2, width / 2
            from_side = block(
                tall,
                [(length, -tall), (length, tall - slant_height), (length - slant_length, tall)],
                lambda x, z: (x, -wide, z + tall),
                (0, width, 0),
            )
            from_above = block(
                wide, [(length, -wide), (length, wide)], lambda x, y: (x, y, 0), (0, 0, height)
            )
            draw.intersect(from_side, from_above)
            draw.synchronize()
            gmsh.write(str(path))
        finally:
            gmsh.finalize()
        return path.read_bytes()


def save_wing(wing, kind):
    """The contents of the file: the whole wing, tip to tip, with every size in mm."""
    return wing_to_stl(wing) if kind == "stl" else wing_to_step(wing)


def wing_stations(wing, count):
    """Distances from the root: evenly spread, then close together round the tip."""
    cap = wing.thickness * wing.chord(HALF_SPAN)
    round_the_tip = HALF_SPAN - cap + cap * np.sin(np.linspace(0, np.pi / 2, 9))
    return np.concatenate([np.linspace(0, HALF_SPAN - cap, count)[:-1], round_the_tip])


def wing_to_stl(wing):
    loops = surface(wing, wing_stations(wing, 60)) * 1000
    # The other half is the same with y turned round. Together they make one grid, tip to tip
    grid = np.concatenate([loops[:0:-1] * [1, -1, 1], loops])
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
    corners = np.concatenate([np.stack([a, b, c], axis=2), np.stack([a, c, d], axis=2)]).reshape(-1, 3, 3)
    size = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    return stl_file(corners[size > 1e-6])


def wing_to_step(wing):
    """Smooth surfaces stretched over sections of the wing, as a CAD user would do it."""
    import gmsh

    # The last section has no thickness, which CAD programs refuse, so the tip ends just before it
    loops = surface(wing, wing_stations(wing, 17)[:-1], steps=30) * 1000
    middle = loops.shape[1] // 2
    with one_at_a_time, tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "wing.step"
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            draw = gmsh.model.occ

            def half(side):
                outlines = []
                for loop in loops * [1, side, 1]:
                    points = [draw.addPoint(*point) for point in loop[:-1]]
                    top = draw.addSpline(points[: middle + 1])
                    bottom = draw.addSpline(points[middle:] + points[:1])
                    outlines.append(draw.addCurveLoop([top, bottom]))
                return [part for part in draw.addThruSections(outlines, makeSolid=True) if part[0] == 3]

            draw.fuse(half(1), half(-1))
            draw.synchronize()
            gmsh.write(str(path))
        finally:
            gmsh.finalize()
        return path.read_bytes()
