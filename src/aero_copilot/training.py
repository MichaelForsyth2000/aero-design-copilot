"""Train the surface network and use it to predict cars it has not seen."""

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import mse_loss

from aero_copilot.cars import POINTS, load_points
from aero_copilot.network import SurfaceNetwork

# A mirrored car has mirrored airflow, so these signs give us every car twice for free
MIRROR_INPUT = [1, -1, 1, 1, -1, 1]  # position x y z, direction x y z
MIRROR_FIELDS = [1, 1, -1, 1]  # pressure, friction x y z


def best_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def downloaded(runs):
    """The cars from this list whose surface has been downloaded."""
    return [run for run in runs if (POINTS / f"car_{run:03d}.npz").exists()]


@dataclass
class Scale:
    """Shifts and stretches every number to about -1 to 1, which networks learn from best."""

    middle: torch.Tensor
    spread: torch.Tensor

    @classmethod
    def of(cls, values):
        values = values.reshape(-1, values.shape[-1])
        return cls(values.mean(dim=0), values.std(dim=0) + 1e-6)

    def shrink(self, values):
        return (values - self.middle) / self.spread

    def restore(self, values):
        return values * self.spread + self.middle


@dataclass
class Cars:
    """Many cars at once: points (cars, points, 6), fields (cars, points, 4), forces (cars, 2)."""

    points: torch.Tensor
    fields: torch.Tensor
    forces: torch.Tensor


def load_surfaces(runs, table, device):
    points, fields = [], []
    for run in runs:
        car = load_points(run)
        points.append(np.hstack([car["centre"], car["normal"]]))
        fields.append(np.hstack([car["pressure"][:, None], car["friction"]]))
    forces = table.loc[runs, ["cd", "cl"]].to_numpy("float32")
    return Cars(*(torch.tensor(np.asarray(part), device=device) for part in [points, fields, forces]))


def corners_of(vertices, triangles):
    """Turn a triangle mesh into network input: every triangle's corners, and their weights."""
    corners = vertices[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(cross, axis=1, keepdims=True)
    points = np.concatenate([corners, np.repeat((cross / size)[:, None], 3, axis=1)], axis=2)
    weight = np.repeat(size / size.mean(), 3, axis=0)
    return (
        torch.tensor(points.reshape(1, -1, 6), dtype=torch.float32),
        torch.tensor(weight[None], dtype=torch.float32),
    )


class Predictor:
    """A network together with the scales it was trained with."""

    def __init__(self, network, scales):
        self.network, self.scales = network, scales

    @torch.no_grad()
    def __call__(self, points, weight=None):
        """Airflow at every point and forces, in real units, for cars shaped (cars, points, 6)."""
        self.network.eval()
        fields, forces = self.network(self.scales["points"].shrink(points), weight)
        return self.scales["fields"].restore(fields), self.scales["forces"].restore(forces)

    def save(self, path):
        scales = {name: (scale.middle, scale.spread) for name, scale in self.scales.items()}
        torch.save({"network": self.network.state_dict(), "scales": scales}, path)

    @classmethod
    def load(cls, path, device):
        saved = torch.load(path, map_location=device, weights_only=True)
        network = SurfaceNetwork().to(device)
        network.load_state_dict(saved["network"])
        return cls(network, {name: Scale(*parts) for name, parts in saved["scales"].items()})


def train(cars, steps, batch=4, points_per_car=2048, seed=0, report=None, seconds=None):
    """Train on random handfuls of points from random cars.

    Stops early after the given number of seconds, which the timing trial uses.
    Returns the predictor and how many steps were done.
    """
    torch.manual_seed(seed)
    device = cars.points.device
    count, available = cars.points.shape[:2]
    scales = {
        "points": Scale.of(cars.points),
        "fields": Scale.of(cars.fields),
        "forces": Scale.of(cars.forces),
    }
    mirror_input = torch.tensor(MIRROR_INPUT, device=device)
    mirror_fields = torch.tensor(MIRROR_FIELDS, device=device)
    network = SurfaceNetwork().to(device)
    optimiser = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=1e-4)
    # Start gently, speed up, then slow down to settle
    pace = torch.optim.lr_scheduler.OneCycleLR(optimiser, 1e-3, total_steps=steps, pct_start=0.1)
    started = time.perf_counter()
    running = None
    for step in range(1, steps + 1):
        network.train()
        chosen = torch.randint(count, (batch, 1), device=device)
        rows = torch.randint(available, (batch, points_per_car), device=device)
        points, fields = cars.points[chosen, rows], cars.fields[chosen, rows]
        flip = torch.rand(batch, 1, 1, device=device) < 0.5
        points = torch.where(flip, points * mirror_input, points)
        fields = torch.where(flip, fields * mirror_fields, fields)

        guess_fields, guess_forces = network(scales["points"].shrink(points))
        loss = mse_loss(guess_fields, scales["fields"].shrink(fields)) + mse_loss(
            guess_forces, scales["forces"].shrink(cars.forces[chosen[:, 0]])
        )
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimiser.step()
        pace.step()

        if step % 100 == 0 or step == steps:
            running = loss.item() if running is None else 0.7 * running + 0.3 * loss.item()
            if report:
                report(step, running, time.perf_counter() - started)
        if seconds and step % 10 == 0:
            loss.item()  # wait for the graphics chip to catch up, so the timing is fair
            if time.perf_counter() - started > seconds:
                break
    return Predictor(network, scales), step


def predict_cars(predictor, cars):
    """Predict one car at a time, using every saved point."""
    results = [predictor(points[None]) for points in cars.points]
    return torch.cat([fields for fields, _ in results]), torch.cat([forces for _, forces in results])


def field_error(actual, predicted):
    """Typical size of the error compared with the size of the thing itself, averaged over cars."""
    gap = (predicted - actual).flatten(1).norm(dim=1)
    return float((gap / actual.flatten(1).norm(dim=1)).mean())
