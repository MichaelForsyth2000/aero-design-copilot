"""Save the car model for the public page, which runs it in the visitor's browser.

There is no Python server behind the public page, so this writes three things it needs:
  dashboard/public/model/car.json      the simulated cars and the smooth curve's settings
  dashboard/public/model/network.bin   the 3D network's weights, for the pressure colours
  dashboard/public/model/air_*.bin     the airflow round a few of the simulated cars
It also saves some of Python's own answers, so the page's tests can check they still match.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from aero_copilot.airflow import X, Z, load_airflow
from aero_copilot.api import NETWORK, load_network, pressure_error, range_check
from aero_copilot.car_model import CarModel
from aero_copilot.cars import load_cars
from aero_copilot.shape import SIZES, CarShape, build_mesh
from aero_copilot.simple_models import MEASUREMENTS

OUT = Path("dashboard/public/model")
ANSWERS = Path("dashboard/src/browser/python-answers.json")
AIRFLOW_CARS = 12  # each is 160 KB, so all 499 would be far too much
AIR_STEPS = 60  # steps per unit of air speed; 127 steps is the most that fits in one byte
INSIDE_CAR = -128
# The copilot needs a paid key, so the public page shows some of its recorded answers instead
RECORDED = Path("results/copilot_answers.csv")
QUESTIONS = [
    "Which has less drag, this car at 340 mm wide or this car at 260 mm tall?",
    "How often is the drag range right for cars with very high drag?",
    "What is the drag coefficient of a Tesla Model 3?",
]


def curve_settings(predictor):
    """Everything needed to rebuild a fitted smooth curve from the cars it was trained on."""
    scaler, curve = predictor.model[0], predictor.model[-1]
    settings = curve.kernel_.get_params()
    return {
        "middle": scaler.mean_.tolist(),
        "spread": scaler.scale_.tolist(),
        "length_scales": settings["k1__k2__length_scale"].tolist(),
        "size": settings["k1__k1__constant_value"],
        "noise": settings["k2__noise_level"],
        "extra": curve.alpha,  # a tiny number scikit-learn adds to keep the sums stable
        "target_middle": float(curve._y_train_mean),
        "target_spread": float(curve._y_train_std),
        "stretch": float(predictor.stretch),
    }


def cars_with_airflow(model):
    """A few cars spread over the whole range of shapes: the one closest to each group's middle."""
    scaled = model.familiarity.scale(model.cars)
    groups = KMeans(AIRFLOW_CARS, n_init=10, random_state=0).fit(scaled)
    return sorted(int(model.cars.index[i]) for i in groups.transform(scaled).argmin(axis=0))


def save_network():
    """All the weights one after another, and a list saying which is which."""
    import torch

    saved = torch.load(NETWORK, map_location="cpu", weights_only=True)
    parts = {name: value.numpy() for name, value in saved["network"].items()}
    for name, (middle, spread) in saved["scales"].items():
        parts |= {f"{name}.middle": middle.numpy(), f"{name}.spread": spread.numpy()}
    np.concatenate([part.ravel() for part in parts.values()]).astype("<f4").tofile(OUT / "network.bin")
    return {name: list(part.shape) for name, part in parts.items()}


def recorded_answers():
    """What the copilot really said to a few questions when it was tested."""
    answers = pd.read_csv(RECORDED).set_index("question")["answer"]
    return [{"question": question, "answer": answers[question]} for question in QUESTIONS]


def python_answers(model, network):
    """What Python says about a spread of designs, some of them outside the simulated sizes."""
    rng = np.random.default_rng(0)
    low, high = model.limits.loc["min"], model.limits.loc["max"]
    designs = []
    for sizes in rng.uniform(low - 0.1 * (high - low), high + 0.1 * (high - low), (40, 6)):
        try:
            shape = CarShape(*sizes)
        except ValueError:
            continue
        designs.append({"sizes": dict(zip(SIZES, sizes)), **model.predict(shape)})
    middle = CarShape(**model.limits.loc["median", SIZES])
    vertices, triangles = build_mesh(middle)
    pressure, drag, lift = network(vertices, triangles)
    found = model.improve(middle)
    return {
        "designs": designs,
        "mesh": {
            "corners": len(vertices), "triangles": len(triangles),
            "vertex_sums": vertices.sum(axis=0).tolist(),
            "some_vertices": vertices[::97].tolist(), "some_triangles": triangles[::97].tolist(),
        },
        "network": {"pressure": pressure[::50].round(5).tolist(), "cd": drag, "cl": lift},
        "improved": {"sizes": found, "cd": model.predict(CarShape(**found))["cd"]},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ANSWERS.parent.mkdir(parents=True, exist_ok=True)
    model, network = CarModel(load_cars()), load_network()
    if network is None:
        raise SystemExit("Train the 3D network first: python3 scripts/train_network.py")

    with_air = cars_with_airflow(model)
    for run in with_air:
        print(f"Airflow of car {run}")
        speed = np.clip(np.round(load_airflow(run) * AIR_STEPS), -127, 127)
        np.where(np.isnan(speed), INSIDE_CAR, speed).astype("int8").tofile(OUT / f"air_{run}.bin")

    table = model.cars[[*SIZES, "slant_angle", "cd", "cl"]].rename_axis("run").reset_index()
    familiarity = model.familiarity
    car = {
        "credit": "Cars from AhmedML by Ashton et al., CC BY-SA 4.0. This file has the same licence.",
        "cars": {name: table[name].tolist() for name in table},
        "measurements": MEASUREMENTS,
        # Exactly what the curves were trained on, as saved by step 1
        "training": model.cars[MEASUREMENTS].to_numpy().tolist(),
        "curves": {target: curve_settings(model.models[target]) for target in ["cd", "cl"]},
        "familiarity": {
            "middle": familiarity.middle.tolist(), "spread": familiarity.spread.tolist(),
            "limit": float(familiarity.limit),
        },
        "limits": {size: model.limits[size].round().to_dict() for size in SIZES},
        "exact_limits": {size: model.limits[size].to_dict() for size in SIZES},
        "range_check": range_check(),
        "pressure_error": pressure_error(),
        "airflow": {
            "cars": with_air, "steps": AIR_STEPS,
            "grid": {
                "left": X[0], "right": X[-1], "columns": len(X),
                "bottom": Z[0], "top": Z[-1], "rows": len(Z),
            },
        },
        "network": save_network(),
        "recorded": recorded_answers(),
    }
    (OUT / "car.json").write_text(json.dumps(car, separators=(",", ":")))
    ANSWERS.write_text(json.dumps(python_answers(model, network), indent=1) + "\n")
    total = sum(path.stat().st_size for path in OUT.iterdir())
    print(f"Saved {total / 1e6:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
