"""Check that the two Docker containers work together.

Start them with docker compose up, then run this inside the dashboard:
    docker compose exec dashboard python scripts/check_docker.py

It tries the login, predicts a car, then sends a wing to the simulation server and compares
its drag with the saved result. It takes about a minute, and needs no Claude key.
"""

import base64
import json
import os
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

from aero_copilot.shape import SIZES
from aero_copilot.wing import Size, Wing, fly

DASHBOARD = "http://localhost:8001"
CLOSE_ENOUGH = 0.5  # counts of drag


def ask(path, password, body=None):
    login = base64.b64encode(f"aero:{password}".encode()).decode()
    headers = {"Authorization": f"Basic {login}", "Content-Type": "application/json"}
    data = json.dumps(body).encode() if body else None
    with urlopen(Request(DASHBOARD + path, data, headers), timeout=60) as reply:
        return json.load(reply)


def check(ok, message):
    print("OK  " if ok else "FAIL", message, flush=True)
    if not ok:
        raise SystemExit(1)


password = os.environ["AERO_PASSWORD"]
try:
    ask("/api/cars", "not the password")
    refused = False
except HTTPError as error:
    refused = error.code == 401
check(refused, "a wrong password is refused")

car = ask("/api/cars", password)["cars"][0]
answer = ask("/api/predict", password, {size: car[size] for size in SIZES})
low, high = answer["cd_range"]
check(low <= car["cd"] <= high, f"car {car['run']}: predicted {answer['cd']:.3f}, simulated {car['cd']:.3f}")
check(bool(answer["pressure"]), "the 3D network drew the pressure on it")

saved = pd.read_csv("results/optimised_wing.csv").set_index("mesh").loc["75k points", "plain_drag"]
with tempfile.TemporaryDirectory() as folder:
    drag = fly(folder, Wing(), Size().scaled(0.75), cores=os.cpu_count()).drag
check(abs(drag - saved) < CLOSE_ENOUGH, f"wing: {drag:.2f} counts, saved result {saved:.2f}")
