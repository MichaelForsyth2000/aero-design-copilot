"""The server behind the dashboard: it predicts drag and lift for any car shape.

Start it from the project folder with:
    uvicorn --factory aero_copilot.api:make_app
"""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from aero_copilot.airflow import X, Z, load_airflow
from aero_copilot.cars import load_cars
from aero_copilot.shape import SIZES, CarShape, blend_corners, build_mesh
from aero_copilot.simple_models import MEASUREMENTS, fit, make_models

MODEL = "Smooth curve"  # the best simple model in step 3
ERRORS = Path("results/simple_models.csv")
NETWORK = Path("models/network_full.pt")
NETWORK_ERRORS = Path("results/network.csv")
PAGE = Path("dashboard/dist")


class Sizes(BaseModel):
    """What the sliders send, all in mm."""

    length: float
    height: float
    width: float
    nose_diameter: float
    slant_length: float
    slant_height: float


def measure(shape):
    """The eight measurements the simple models were trained on, as a one-row table."""
    row = asdict(shape) | {
        "slant_surface": np.hypot(shape.slant_length, shape.slant_height),
        "slant_angle": shape.slant_angle,
    }
    return pd.DataFrame([row])[MEASUREMENTS]


def typical_errors():
    """How far off the model was on random cars it had not seen, from step 3."""
    if not ERRORS.exists():
        return None
    table = pd.read_csv(ERRORS).query("test == 'Random cars' and model == @MODEL")
    return dict(zip(table["predicts"], table["typical_error"]))


def load_network():
    """The trained 3D network as a function from a mesh to pressures, or None before training."""
    if not NETWORK.exists():
        return None
    try:
        from aero_copilot.training import Predictor, corners_of
    except ImportError:  # PyTorch is optional
        return None
    # The processor is quick enough for one car, and copes with several requests at once
    predictor = Predictor.load(NETWORK, "cpu")

    def pressure(vertices, triangles):
        fields, _ = predictor(*corners_of(vertices, triangles))
        return blend_corners(fields[0, :, 0].numpy(), vertices, triangles)

    return pressure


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
    models = {target: fit(make_models()[MODEL], cars, target) for target in ["cd", "cl"]}
    limits = cars[SIZES].agg(["min", "max", "median"])
    spread = cars[SIZES].std()

    app = FastAPI(title="Aero design copilot")

    @app.get("/api/cars")
    def simulated_cars():
        """Everything the page needs once, when it opens."""
        table = cars[[*SIZES, "slant_angle", "cd", "cl"]].round(4)
        return {
            "limits": {size: limits[size].round().to_dict() for size in SIZES},
            "typical_error": typical_errors(),
            "pressure_error": pressure_error(),
            "airflow_grid": {
                "left": X[0], "right": X[-1], "columns": len(X),
                "bottom": Z[0], "top": Z[-1], "rows": len(Z),
            },
            "cars": table.rename_axis("run").reset_index().to_dict("records"),
        }

    @app.post("/api/predict")
    def predict(sizes: Sizes):
        """Drag, lift and the 3D shape of one design."""
        try:
            shape = CarShape(**sizes.model_dump())
        except ValueError as problem:
            raise HTTPException(422, str(problem)) from problem
        row = measure(shape)
        vertices, triangles = build_mesh(shape)
        gaps = ((cars[SIZES] - row[SIZES].iloc[0]) / spread).pow(2).sum(axis=1)
        return {
            "cd": float(models["cd"].predict(row)[0]),
            "cl": float(models["cl"].predict(row)[0]),
            "slant_angle": float(shape.slant_angle),
            "closest_car": int(gaps.idxmin()),
            "vertices": vertices.round(5).ravel().tolist(),
            "triangles": triangles.ravel().tolist(),
            # One number per triangle corner, so colours can change sharply at an edge
            "pressure": network(vertices, triangles).round(3).tolist() if network else None,
        }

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
