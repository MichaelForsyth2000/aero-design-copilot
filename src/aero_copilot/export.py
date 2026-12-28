"""Save a car as an STL file (triangles, for 3D printing) or a STEP file (exact, for CAD)."""

import tempfile
from dataclasses import astuple
from pathlib import Path

import numpy as np

from aero_copilot.shape import build_mesh
from aero_copilot.upload import one_at_a_time

FORMATS = {"stl": "model/stl", "step": "model/step"}


def save_car(shape, kind):
    """The contents of the file, with every size in mm."""
    return to_stl(shape) if kind == "stl" else to_step(shape)


def to_stl(shape):
    vertices, triangles = build_mesh(shape, nose_steps=48)
    corners = vertices[triangles] * 1000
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
