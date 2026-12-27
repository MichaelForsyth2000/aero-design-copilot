"""Download the AhmedML cars and keep a small sample of each one.

Each surface file is about 80 MB, 40 GB in total. This script downloads a few at
a time, checks them, saves 32,768 points per car and deletes the original.
Safe to stop and rerun: finished cars are skipped.

Data: AhmedML (Ashton et al. 2024), CC BY-SA 4.0
https://huggingface.co/datasets/neashton/ahmedml
"""

import argparse
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars

from aero_copilot.cars import POINTS, RAW, load_cars
from aero_copilot.surface import drag_and_lift, read_surface, sample_points

REPO = "neashton/ahmedml"
VERSION = "02688c727cdb8dc8678e28abc6bbbb7e93c5fa15"  # so everyone gets the same files
TABLES = ["force_mom_all.csv", "geo_parameters_all.csv", "splits/manifest.json"]
POINTS_PER_CAR = 32_768


def fetch(name, folder):
    path = hf_hub_download(REPO, name, repo_type="dataset", revision=VERSION, local_dir=folder)
    return Path(path)


def prepare(run, published):
    """Download one car, check it, save its points. Returns the error in drag."""
    with tempfile.TemporaryDirectory(dir=RAW, prefix="unfinished_") as folder:  # deleted as soon as we finish
        surface = read_surface(fetch(f"run_{run}/boundary_{run}.vtp", folder))
    drag, lift = drag_and_lift(surface)
    points = sample_points(surface, POINTS_PER_CAR, np.random.default_rng(run))
    partial = POINTS / f"car_{run:03d}.part.npz"
    np.savez(partial, drag=drag, lift=lift, **points)
    partial.rename(POINTS / f"car_{run:03d}.npz")  # so a half-written file never looks finished
    return drag - published


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only the first N cars")
    parser.add_argument("--workers", type=int, default=3, help="cars to download at once")
    args = parser.parse_args()

    disable_progress_bars()
    RAW.mkdir(parents=True, exist_ok=True)
    POINTS.mkdir(parents=True, exist_ok=True)
    for leftover in RAW.glob("unfinished_*"):  # from a run that was stopped part way
        shutil.rmtree(leftover)
    for name in TABLES:
        fetch(name, RAW)

    cars = load_cars().iloc[: args.limit]
    todo = [run for run in cars.index if not (POINTS / f"car_{run:03d}.npz").exists()]
    print(f"{len(cars) - len(todo)} cars already done, {len(todo)} to download")

    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(prepare, run, cars.loc[run, "cd"]): run for run in todo}
        for done, job in enumerate(as_completed(jobs), start=1):
            run = jobs[job]
            try:
                error = job.result()
                print(f"[{done}/{len(todo)}] car {run}: drag off by {error:+.4f}", flush=True)
            except Exception as problem:  # carry on, so one bad download can't stop the rest
                failed.append(run)
                print(f"[{done}/{len(todo)}] car {run} FAILED: {problem}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} cars failed. Run the same command again to retry them.")
    print("All cars ready")


if __name__ == "__main__":
    main()
