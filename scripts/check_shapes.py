"""Rebuild every downloaded car from its six sizes and compare it with the real surface."""

import numpy as np

from aero_copilot.cars import POINTS, load_cars, load_points
from aero_copilot.shape import CarShape, build_mesh, distance_to_surface

SIZES = ["length", "height", "width", "nose_diameter", "slant_length", "slant_height"]

cars = load_cars().dropna()
ready = [run for run in cars.index if (POINTS / f"car_{run:03d}.npz").exists()]
if not ready:
    raise SystemExit("No cars found. Run scripts/download_cars.py first.")

worst = {}
for run in ready:
    shape = CarShape(*cars.loc[run, SIZES])
    build_mesh(shape)  # would stop here if a real car could not be built
    worst[run] = distance_to_surface(shape, load_points(run)["centre"]).max()

values = np.array(list(worst.values()))
print(f"{len(ready)} cars rebuilt")
print(f"Worst gap on a typical car: {np.median(values):.2f} mm")
print(f"Worst gap on any car: {values.max():.2f} mm (car {max(worst, key=worst.get)})")
print("\nSlider limits, in mm:")
print(cars.loc[ready, SIZES].agg(["min", "max"]).round(0).to_string())
