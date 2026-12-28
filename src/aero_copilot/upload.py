"""Read someone's own STL or STEP file and get it ready for the models."""

import tempfile
from dataclasses import astuple
from pathlib import Path
from threading import Lock

import numpy as np
import vtk
from scipy.optimize import least_squares
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from aero_copilot.shape import GROUND_GAP, CarShape, build_mesh, distance_to_surface, sample_mesh

MOST_TRIANGLES = 10_000  # more than this only slows the page down
LONGEST_EDGE = 0.04  # metres; the network needs points in the middle of flat sides too
CLOSE_ENOUGH = 5  # mm between the file and a car body the simple model knows

# Which way of the file ends up pointing upwards: +z, -z, +y, -y, +x, -x
UPS = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
    [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
]
QUARTER_TURN = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
one_at_a_time = Lock()  # gmsh can only work on one file at once


def read_file(name, data):
    """Corner positions and triangles from the contents of an STL or STEP file."""
    kind = Path(name).suffix.lower()
    if kind not in [".stl", ".step", ".stp"]:
        raise ValueError("only STL and STEP files can be read")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{kind}"
        path.write_bytes(data)
        vertices, triangles = read_stl(path) if kind == ".stl" else read_step(path)
    if len(triangles) < 4 or not np.isfinite(vertices).all() or np.ptp(vertices, axis=0).min() <= 0:
        raise ValueError("the file has no solid shape in it")
    return vertices, triangles


def read_stl(path):
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    return to_arrays(reader.GetOutput())


def read_step(path):
    """STEP files hold exact curves, so gmsh covers them with triangles first."""
    try:
        import gmsh
    except ImportError as problem:
        raise ValueError('STEP files need gmsh: pip install -e ".[app]"') from problem
    with one_at_a_time:
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.open(str(path))
            box = np.array(gmsh.model.getBoundingBox(-1, -1))
            longest = np.ptp(box.reshape(2, 3), axis=0).max()
            gmsh.option.setNumber("Mesh.MeshSizeMin", longest / 60)
            gmsh.option.setNumber("Mesh.MeshSizeMax", longest / 25)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)  # keep flat sides coarse
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
            gmsh.model.mesh.generate(2)
            tags, places, _ = gmsh.model.mesh.getNodes()
            _, corners = gmsh.model.mesh.getElementsByType(2)
        except Exception as problem:  # gmsh raises plain exceptions for every kind of bad file
            raise ValueError("the STEP file could not be read") from problem
        finally:
            gmsh.finalize()
    order = np.argsort(tags)
    return places.reshape(-1, 3)[order], np.searchsorted(tags[order], corners).reshape(-1, 3)


def to_arrays(mesh):
    if not mesh.GetNumberOfPolys():
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    vertices = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    return vertices, vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(int)


def to_polydata(vertices, triangles):
    points, cells, mesh = vtk.vtkPoints(), vtk.vtkCellArray(), vtk.vtkPolyData()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    cells.SetData(3, numpy_to_vtk(triangles.ravel(), deep=True, array_type=vtk.VTK_ID_TYPE))
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    return mesh


def run(step, mesh):
    step.SetInputData(mesh)
    step.Update()
    return step.GetOutput()


def tidy(vertices, triangles):
    """Join loose triangles, face them all outwards, and even out their sizes."""
    mesh = run(vtk.vtkCleanPolyData(), to_polydata(vertices, triangles))
    mesh = run(vtk.vtkTriangleFilter(), mesh)  # drops anything squashed flat by the cleaning
    if mesh.GetNumberOfPolys() > MOST_TRIANGLES:
        fewer = vtk.vtkDecimatePro()
        fewer.PreserveTopologyOn()
        fewer.SetTargetReduction(1 - MOST_TRIANGLES / mesh.GetNumberOfPolys())
        mesh = run(fewer, mesh)
    split = vtk.vtkAdaptiveSubdivisionFilter()
    split.SetMaximumEdgeLength(LONGEST_EDGE)
    mesh = run(split, mesh)
    face = vtk.vtkPolyDataNormals()
    face.SplittingOff()
    face.ConsistencyOn()
    vertices, triangles = to_arrays(run(face, mesh))
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    size = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if (a * np.cross(b, c)).sum() < 0:  # the shape is inside out
        triangles = triangles[:, ::-1]
    return vertices, triangles[size > 1e-12]


def to_metres(vertices):
    """Work out the units, or shrink the shape to one metre. Returns it and whether it shrank."""
    longest = np.ptp(vertices, axis=0).max()
    for unit in [1, 1000]:  # metres, then millimetres
        if 0.5 <= longest / unit <= 2:
            return vertices / unit, False
    return vertices / longest, True


def place(vertices, up, turns):
    """Turn the shape, then stand it where the simulated cars stood."""
    turned = vertices @ np.array(UPS[up]).T @ np.linalg.matrix_power(QUARTER_TURN, turns).T
    low, high = turned.min(axis=0), turned.max(axis=0)
    return turned - [high[0], (low[1] + high[1]) / 2, low[2] - GROUND_GAP]


def match_body(points):
    """The six sizes that fit these surface points best, and how far off they are in mm."""
    length, width, height = np.ptp(points, axis=0) * 1000
    smallest = min(length, width, height)

    def build(rest):
        return CarShape(length, height, width, *rest)

    fit = least_squares(
        lambda rest: distance_to_surface(build(rest), points),
        [0.6 * smallest, 0.16 * length, 0.4 * height],
        bounds=([1, 1, 1], [0.9 * smallest, 0.5 * length, 0.95 * height]),
        x_scale=[smallest, length, height],
    )
    shape = build(fit.x)
    return shape, float(np.quantile(distance_to_surface(shape, points), 0.99))


def best_way_round(vertices, triangles):
    """Try all 24 ways to place the shape and keep the one most like a simulated car."""
    points, _ = sample_mesh(vertices, triangles, 400, np.random.default_rng(0))
    # The furthest corners have to be there, because they set the length, width and height
    points = np.vstack([points, vertices[vertices.argmin(axis=0)], vertices[vertices.argmax(axis=0)]])
    ways = []
    for up in range(6):
        for turns in range(4):
            placed = place(points, up, turns)
            gap = match_body(placed)[1]
            # If nothing fits, a shape most likely points along its longest side
            sideways = np.ptp(placed[:, 0]) < 0.999 * np.ptp(points, axis=0).max()
            ways.append((sideways, gap, up, turns))
    fits = [way for way in ways if way[1] < CLOSE_ENOUGH]
    return min(fits or ways, key=lambda way: (way[0], round(way[1], 1)))[2:]


def surface_area(vertices, triangles):
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2


def compare_with_body(vertices, triangles):
    """The closest car body, how far off it is in mm, and whether that is close enough."""
    points, _ = sample_mesh(vertices, triangles, 4000, np.random.default_rng(0))
    points = np.vstack([points, vertices[vertices.argmin(axis=0)], vertices[vertices.argmax(axis=0)]])
    shape, gap = match_body(points)
    # A shape with a side missing can lie on the body everywhere, but its area gives it away
    ratio = surface_area(vertices, triangles) / surface_area(*build_mesh(shape))
    return shape, gap, gap < CLOSE_ENOUGH and abs(ratio - 1) < 0.05


def inside_limits(shape, limits, slack=1):
    """Whether every size (mm) is within what was simulated."""
    sizes = np.array(astuple(shape))
    return bool(((sizes >= limits.loc["min"] - slack) & (sizes <= limits.loc["max"] + slack)).all())
