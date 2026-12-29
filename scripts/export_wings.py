"""Collect the wings for the dashboard: their shapes, simulated pressures, and how each was found.

Run it from the project folder after optimise_wing.py, smart_search.py and compare_adjoint.py.
It writes dashboard/public/wings.json, which is small enough to commit, so the dashboard can show
the wings without the simulations.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aero_copilot.su2 import read_wing
from aero_copilot.wing import HALF_SPAN, LIFT, SPEED, Wing, pressure_on, surface_grid
from aero_copilot.wing_search import LIMITS, NAMES, allowed, to_wing

RUNS = Path("data/su2")
MESH = "176k points"  # the pressures come from this simulation of each wing
SAVED = Path("dashboard/public/wings.json")


def shape(wing):
    """Where the points are along (x) and up (z), in whole mm. y is the same for every wing."""
    grid = np.rint(1000 * surface_grid(wing)).astype(int)
    return {"x": grid[..., 0].tolist(), "z": grid[..., 2].tolist()}


def design_of(row):
    return {name: float(row[name]) for name in NAMES}


def with_pressure(name, how, wing, design, folder, drag):
    pressure = pressure_on(surface_grid(wing), read_wing(RUNS / folder / "surface_flow.vtu"))
    return {
        "name": name, "how": how, "design": design, "drag": drag.round(1).to_dict(),
        **shape(wing), "pressure": pressure.astype(float).round(3).tolist(),
    }  # fmt: skip


def steps_of(wings, limit):
    """Every wing one search simulated, in order. Some were not allowed to win."""
    return [
        {
            "drag": None if pd.isna(row["drag"]) else round(row["drag"], 1),
            "allowed": bool(row["lift_centre"] <= limit),
            "design": design_of(row),
            **shape(to_wing(row)),
        }
        for _, row in wings.iterrows()
    ]


checks = pd.read_csv("results/smart_search_wing.csv").set_index("mesh")
adjoint = pd.read_csv("results/adjoint_wing.csv").set_index("mesh")
searched, climbed = pd.read_csv("results/smart_search.csv"), pd.read_csv("results/adjoint.csv")
limit = pd.read_csv("results/optimised_wing.csv")["plain_lift_centre"].iloc[0]

# The run of each method that found its best wing
found = searched.loc[allowed(searched, limit)["drag"].idxmin()]
ai_steps = searched[searched["search"] == found["search"]]
climbed_to = climbed.loc[allowed(climbed, limit + 0.0005)["drag"].idxmin()]
adjoint_steps = climbed[climbed["start"] == climbed_to["start"]]

plain = Wing()
plain_design = {name: 0.0 for name in NAMES} | {"camber": plain.camber}
wings = {
    "plain": with_pressure(
        "Plain wing", "Where I started", plain, plain_design,
        f"optimise_wing/plain {MESH}", checks["plain_drag"],
    ),
    "ai": with_pressure(
        "AI search", "The model chose which wing to simulate next", to_wing(found), design_of(found),
        f"smart_search/best {MESH}", checks["drag"],
    ),
    "adjoint": with_pressure(
        "Adjoint method", "Slopes from the flow equations showed which way to go",
        to_wing(climbed_to), design_of(climbed_to), f"adjoint/best {MESH}", adjoint["adjoint_drag"],
    ),
}  # fmt: skip
page = {
    "half_span": HALF_SPAN,
    "speed": SPEED,
    "lift": LIFT,
    "limits": LIMITS,
    "y": np.rint(1000 * surface_grid(plain)[:, 0, 1]).astype(int).tolist(),
    "wings": wings,
    "searches": {
        "ai": {"chosen_from": 8, "steps": steps_of(ai_steps, limit)},
        "adjoint": {"chosen_from": 1, "steps": steps_of(adjoint_steps, limit + 0.0005)},
    },
}
SAVED.parent.mkdir(exist_ok=True)
SAVED.write_text(json.dumps(page, separators=(",", ":")) + "\n")
print(f"Saved {SAVED} ({SAVED.stat().st_size / 1e6:.1f} MB)")
for wing in wings.values():
    print(f"{wing['name']}: {wing['drag'][MESH]} counts, pressure {np.min(wing['pressure'])} to {np.max(wing['pressure'])}")
