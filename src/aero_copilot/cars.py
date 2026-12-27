"""Load the car data that scripts/download_cars.py saved."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "neashton/ahmedml"
VERSION = "02688c727cdb8dc8678e28abc6bbbb7e93c5fa15"  # so everyone gets the same files

RAW = Path("data/raw/ahmedml")
POINTS = Path("data/processed/cars")

SHAPE = {
    "body-length": "length",
    "body-height": "height",
    "body-width": "width",
    "front-arc-diameter": "nose_diameter",
    "slant-angle-length": "slant_length",
    "slant-angle-height": "slant_height",
    "slant-surface-length": "slant_surface",
    "slant-angle-degrees": "slant_angle",
}


def load_cars():
    """One row per car: its shape in mm, slant angle in degrees, drag (cd) and lift (cl)."""
    forces = pd.read_csv(RAW / "force_mom_all.csv", skipinitialspace=True)
    shapes = pd.read_csv(RAW / "geo_parameters_all.csv").rename(columns=SHAPE)
    # The authors did not publish the shape of car 500, so its row has gaps
    return forces.merge(shapes, on="run", how="left").set_index("run")


def load_split(name):
    """Car numbers for training, validation and test, e.g. load_split("low_drag")."""
    splits = json.loads((RAW / "splits" / "manifest.json").read_text())
    return {
        part: [int(run.removeprefix("run_")) for run in splits[f"{name}_{part}"]]
        for part in ["train", "val", "test"]
    }


def load_points(run):
    """The saved surface points of one car, as a dictionary of arrays."""
    with np.load(POINTS / f"car_{run:03d}.npz") as file:
        return {name: file[name] for name in file.files}
