"""The server behind the dashboard: it predicts drag and lift for any car shape.

Start it from the project folder with:
    uvicorn --factory aero_copilot.api:make_app
"""

from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from aero_copilot.airflow import X, Z, load_airflow
from aero_copilot.cars import load_cars
from aero_copilot.export import FORMATS, save_car
from aero_copilot.optimise import lowest_drag, volume, with_angles
from aero_copilot.shape import SIZES, CarShape, blend_corners, build_mesh
from aero_copilot.simple_models import MEASUREMENTS, fit, make_models
from aero_copilot.trust import Familiarity, RangePredictor
from aero_copilot.upload import (
    CLOSE_ENOUGH, best_way_round, compare_with_body, inside_limits, place, read_file, tidy,
    to_metres,
)

MODEL = "Smooth curve"  # the best simple model in step 3
RANGE_CHECK = Path("results/error_ranges.csv")
NETWORK = Path("models/network_full.pt")
NETWORK_ERRORS = Path("results/network.csv")
PAGE = Path("dashboard/dist")
BIGGEST_FILE = 50_000_000  # bytes


class Sizes(BaseModel):
    """What the sliders send, all in mm."""

    length: float
    height: float
    width: float
    nose_diameter: float
    slant_length: float
    slant_height: float


UpWay = Annotated[int | None, Query(ge=0, le=5)]
Turns = Annotated[int | None, Query(ge=0, le=3)]


def drawing(vertices, triangles, pressure):
    """What the page needs to draw a shape."""
    return {
        "vertices": vertices.round(5).ravel().tolist(),
        "triangles": triangles.ravel().tolist(),
        # One number per triangle corner, so colours can change sharply at an edge
        "pressure": None if pressure is None else pressure.round(3).tolist(),
    }


def measure(shape):
    """The eight measurements the simple models were trained on, as a one-row table."""
    return with_angles(pd.DataFrame([asdict(shape)]))[MEASUREMENTS]


def range_check():
    """How often the drag range held the simulated value, for each kind of unseen car."""
    if not RANGE_CHECK.exists():
        return None
    table = pd.read_csv(RANGE_CHECK).query("predicts == 'cd'")
    return dict(zip(table["test"], table["inside_range"]))


def load_network():
    """The trained 3D network as a function from a mesh to its airflow, or None before training."""
    if not NETWORK.exists():
        return None
    try:
        from aero_copilot.training import Predictor, corners_of
    except ImportError:  # PyTorch is optional
        return None
    # The processor is quick enough for one car, and copes with several requests at once
    predictor = Predictor.load(NETWORK, "cpu")

    def airflow(vertices, triangles):
        """Pressure at every triangle corner, then the drag and lift of the whole shape."""
        fields, forces = predictor(*corners_of(vertices, triangles))
        return blend_corners(fields[0, :, 0].numpy(), vertices, triangles), *forces[0].tolist()

    return airflow


def pressure_error():
    """The network's typical pressure error on random cars, as a fraction."""
    if not NETWORK_ERRORS.exists():
        return None
    errors = pd.read_csv(NETWORK_ERRORS).query("test == 'Random cars'")["pressure_error"]
    return float(errors.iloc[0]) if len(errors) else None


def make_app(cars=None, network=None):
    if cars is None:
        cars, network = load_cars(), load_network()
    cars = cars.dropna()  # car 500 has no published shape
    models = {
        target: RangePredictor(fit(make_models()[MODEL], cars, target)) for target in ["cd", "cl"]
    }
    familiarity = Familiarity(cars)
    limits = cars[SIZES].agg(["min", "max", "median"])
    spread = cars[SIZES].std()

    app = FastAPI(title="Aero design copilot")

    @app.get("/api/cars")
    def simulated_cars():
        """Everything the page needs once, when it opens."""
        table = cars[[*SIZES, "slant_angle", "cd", "cl"]].round(4)
        return {
            "limits": {size: limits[size].round().to_dict() for size in SIZES},
            "range_check": range_check(),
            "pressure_error": pressure_error(),
            "airflow_grid": {
                "left": X[0], "right": X[-1], "columns": len(X),
                "bottom": Z[0], "top": Z[-1], "rows": len(Z),
            },
            "cars": table.rename_axis("run").reset_index().to_dict("records"),
        }

    def checked(sizes):
        try:
            return CarShape(**sizes.model_dump())
        except ValueError as problem:
            raise HTTPException(422, str(problem)) from problem

    @app.post("/api/improve")
    def improve(sizes: Sizes):
        """The lowest-drag car found with at least as much space inside as this one."""
        row = measure(checked(sizes))
        start = row[SIZES].clip(limits.loc["min"], limits.loc["max"], axis=1)
        found = lowest_drag(models["cd"], limits, volume(start).iloc[0], familiarity, start.iloc[0])
        return {
            "sizes": found[SIZES].iloc[0].to_dict(),
            "before": float(models["cd"](row)[0][0]),
            "after": float(models["cd"](found)[0][0]),
        }

    @app.get("/api/save/car.{kind}")
    def save(kind: str, sizes: Annotated[Sizes, Query()]):
        """One design as a file for CAD (STEP) or 3D printing (STL)."""
        if kind not in FORMATS:
            raise HTTPException(404, "cars can be saved as STL or STEP")
        return Response(
            save_car(checked(sizes), kind), media_type=FORMATS[kind],
            headers={"Content-Disposition": f'attachment; filename="car.{kind}"'},
        )

    @app.post("/api/predict")
    def predict(sizes: Sizes):
        """Drag, lift and the 3D shape of one design."""
        shape = checked(sizes)
        row = measure(shape)
        vertices, triangles = build_mesh(shape)
        gaps = ((cars[SIZES] - row[SIZES].iloc[0]) / spread).pow(2).sum(axis=1)
        drag, lift = ([float(value[0]) for value in models[target](row)] for target in ["cd", "cl"])
        pressure = network(vertices, triangles)[0] if network else None
        return {
            "cd": drag[0],
            "cl": lift[0],
            "cd_range": drag[1:],
            "cl_range": lift[1:],
            "unusual": bool(familiarity.unusual(row)[0]),
            "slant_angle": float(shape.slant_angle),
            "closest_car": int(gaps.idxmin()),
        } | drawing(vertices, triangles, pressure)

    def predict_file(name, data, up, turns):
        vertices, triangles = read_file(name, data)
        vertices, shrunk = to_metres(vertices)
        vertices, triangles = tidy(vertices, triangles)
        if up is None or turns is None:
            up, turns = best_way_round(vertices, triangles)
        vertices = place(vertices, up, turns)
        shape, gap, matches = compare_with_body(vertices, triangles)
        reply = {"up": up, "turns": turns, "shrunk": shrunk, "gap": gap, "sizes": None, "guess": None}
        if matches and inside_limits(shape, limits):
            return reply | {"sizes": {size: float(getattr(shape, size)) for size in SIZES}}
        if network is None:
            raise ValueError(
                "this shape is not like the simulated cars, and only the 3D network could guess "
                "its drag. Train it first with scripts/train_network.py"
            )
        # No range here: nothing like this was in the simulations, so there is nothing to test it on
        if matches:
            reason = "it is the right kind of shape, but its sizes are outside the simulated cars"
        elif gap < CLOSE_ENOUGH:
            reason = "part of its surface is missing or there is extra surface inside"
        else:
            reason = f"parts of it are {gap:.0f} mm away from the closest car body that was simulated"
        pressure, drag, lift = network(vertices, triangles)
        guess = {"cd": drag, "cl": lift, "reason": reason} | drawing(vertices, triangles, pressure)
        return reply | {"guess": guess}

    @app.post("/api/upload")
    async def upload(request: Request, name: str, up: UpWay = None, turns: Turns = None):
        """Someone's own STL or STEP file. If it matches a simulated kind of car, send its sizes."""
        data = bytearray()
        async for part in request.stream():
            data += part
            if len(data) > BIGGEST_FILE:
                raise HTTPException(413, "files can be up to 50 MB")
        try:
            return await run_in_threadpool(predict_file, name, bytes(data), up, turns)
        except ValueError as problem:
            raise HTTPException(422, str(problem)) from problem

    @app.get("/api/airflow/{run}")
    def airflow(run: int):
        """Air velocity around one simulated car, as plain 32-bit numbers to keep it small."""
        if run not in cars.index:
            raise HTTPException(404, f"there is no car {run}")
        try:
            velocity = load_airflow(run)
        except Exception as problem:  # no internet, or the dataset site is busy
            raise HTTPException(502, "its slice could not be downloaded") from problem
        return Response(velocity.astype("<f4").tobytes(), media_type="application/octet-stream")

    if PAGE.exists():  # made by "npm run build" in the dashboard folder
        app.mount("/", StaticFiles(directory=PAGE, html=True))
    return app
