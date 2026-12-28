"""Check SU2 against a real wing in a real wind tunnel, before trusting it with new wings.

The ONERA M6 wing is the usual test for this kind of simulation. Its wind tunnel measurements
were published in 1979 (Schmitt and Charpin, AGARD AR-138). First build the Docker image, once:
    docker build -t aero-su2 -f docker/su2.Dockerfile docker
"""

import argparse
import time
from pathlib import Path

import httpx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aero_copilot.plotting import MUTED, SERIES, add_title, use_style
from aero_copilot.su2 import pressure_at, read_wing, simulate, slice_wing

GITHUB = "https://raw.githubusercontent.com"
FILES = {  # both fixed to one version, so everyone gets the same files
    "mesh.su2": f"{GITHUB}/su2code/Tutorials/310ae180a7789803df0bba1bf53bbe73ec2e6e1e"
    "/compressible_flow/Inviscid_ONERAM6/mesh_ONERAM6_inv_ffd.su2",
    "wind_tunnel.dat": f"{GITHUB}/crumsey/turbmodels/20a39f549dbff988a6accc421ac84dafc4487695"
    "/Onerawingnumerics_val/case_2308.dat",
}
FOLDER = Path("data/su2/onera_m6")
SPAN = 1.1963  # metres from the root to the tip
STATIONS = [0.20, 0.44, 0.65, 0.80, 0.90, 0.96, 0.99]  # where the pressure taps were
SHOWN = [0.20, 0.44, 0.65, 0.90]
# NASA's FUN3D simulation on 61 million points, which includes friction (Turbulence Modeling Resource).
# Only the pressure part of its drag can be compared with a simulation without friction.
NASA = {"lift": 0.2695, "drag": 0.0117}

WALLS = "( UPPER_SIDE, LOWER_SIDE, TIP )"
CASE = {
    "MESH_FILENAME": "mesh.su2",
    "MACH_NUMBER": 0.8395,
    "AOA": 3.06,
    "REF_AREA": 0.7532,
    "REF_LENGTH": 0.64607,
    "MARKER_EULER": WALLS,
    "MARKER_MONITORING": WALLS,
    "MARKER_PLOTTING": WALLS,
    "MARKER_FAR": "( XNORMAL_FACES, ZNORMAL_FACES, YNORMAL_FACE )",
    "MARKER_SYM": "( SYMMETRY_FACE )",
}


def read_measurements(path):
    """The wind tunnel pressures: one row per pressure tap."""
    rows = [line.split() for line in path.read_text().splitlines() if line[:3].strip()[:1].isdigit()]
    table = pd.DataFrame(np.array(rows, float), columns=["station", "tap", "along", "height", "pressure"])
    # The taps are numbered from the front edge along the bottom, then from the back over the top
    lower = table.groupby("station")["along"].transform(lambda along: along.idxmin())
    table["upper"] = table.index > lower
    table["station"] = table["station"].map(lambda number: STATIONS[int(number) - 1])
    return table


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--cores", type=int, default=4)
args = parser.parse_args()

FOLDER.mkdir(parents=True, exist_ok=True)
for name, address in FILES.items():
    if not (FOLDER / name).exists():
        print(f"Downloading {name}")
        answer = httpx.get(address, timeout=60)
        answer.raise_for_status()
        (FOLDER / name).write_bytes(answer.content)

print(f"Simulating the ONERA M6 wing on {args.cores} cores (one to three minutes)")
started = time.perf_counter()
history = simulate(FOLDER, CASE, args.cores)
last = history.iloc[-1]
print(f"Finished in {time.perf_counter() - started:.0f} seconds, {len(history)} iterations")
if last["leftover"] > -8:
    raise SystemExit("The simulation did not settle, so its results cannot be trusted")

wing = read_wing(FOLDER / "surface_flow.vtu")
measured = read_measurements(FOLDER / "wind_tunnel.dat")
rows, curves = [], {}
for station, taps in measured.groupby("station"):
    curves[station] = slice_wing(wing, station * SPAN)
    for upper, side in taps.groupby("upper"):
        gap = pressure_at(curves[station], side["along"], upper) - side["pressure"]
        rows.append({"station": station, "side": "upper" if upper else "lower",
                     "typical_gap": gap.abs().mean(), "taps": len(side)})
gaps = pd.DataFrame(rows)
forces = pd.DataFrame({"this_simulation": last[["lift", "drag"]], "nasa_with_friction": NASA})
Path("results").mkdir(exist_ok=True)
gaps.round(4).to_csv("results/onera_m6_pressure.csv", index=False)
forces.round(4).rename_axis("force").to_csv("results/onera_m6_forces.csv")
print(forces.astype(float).round(4).to_string())
print("\nTypical gap in pressure coefficient from the wind tunnel:")
print(gaps.pivot(index="station", columns="side", values="typical_gap").round(3).to_string())

use_style()
fig, axes = plt.subplots(2, 2, figsize=(9, 7.4), sharex=True, sharey=True)
fig.subplots_adjust(left=0.09, right=0.98, top=0.81, bottom=0.08, wspace=0.08, hspace=0.2)
for ax, station in zip(axes.flat, SHOWN):
    for upper in [True, False]:
        side = curves[station][curves[station]["upper"] == upper]
        ax.plot(side["along"], side["pressure"], color=SERIES[0], lw=1.8,
                label="Simulated" if upper else None)
    taps = measured[measured["station"] == station]
    ax.scatter(taps["along"], taps["pressure"], s=26, color=SERIES[1], edgecolor="white",
               linewidth=0.8, zorder=3, label="Measured in the wind tunnel")
    ax.set_title(f"{station:.0%} of the way to the tip", size=10.5, color=MUTED, loc="left")
axes[0, 0].invert_yaxis()  # shared by all four; suction at the top, as is usual for wings
for ax in axes[1]:
    ax.set_xlabel("Front edge to back edge")
for ax in axes[:, 0]:
    ax.set_ylabel("Pressure coefficient")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.89), ncol=2, columnspacing=1.4)
add_title(fig, "SU2 matches the wind tunnel, but puts the shock slightly too far back",
          "Air pressure around the ONERA M6 wing at 84% of the speed of sound. Suction is upwards.")
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/onera_m6.png")
print("\nSaved figures/onera_m6.png")
