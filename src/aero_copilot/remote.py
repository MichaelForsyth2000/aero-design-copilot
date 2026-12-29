"""Run SU2 on another computer, through the server in simulator.py.

Set AERO_SIMULATOR to its address and every wing script uses it, without any other change.
"""

import io
import time
import zipfile
from pathlib import Path

from aero_copilot.login import USER, find_password

PATIENCE = 60  # seconds without an answer before giving up on a simulation already running


def files_to_send(folder):
    """What SU2 reads: the settings, the mesh, and the flow to start from if there is one."""
    folder = Path(folder)
    lines = [line.partition("=") for line in (folder / "run.cfg").read_text().splitlines()]
    settings = {name.strip(): value.strip() for name, _, value in lines}
    start = [folder / "solution.csv"]
    return [folder / "run.cfg", folder / settings["MESH_FILENAME"], *(p for p in start if p.exists())]


def connect(address):
    import httpx  # only needed here

    login = (USER, password) if (password := find_password()) else None
    return httpx.Client(base_url=address, auth=login, timeout=httpx.Timeout(30, read=300, write=300))


def ask(client, method, path, **more):
    """One request. The server's own explanation is used if it refuses."""
    reply = client.request(method, path, **more)
    if reply.status_code == 401:
        raise RuntimeError("The simulation computer refused the password. Check AERO_PASSWORD")
    if reply.is_error:
        try:
            reason = reply.json()["detail"]
        except (ValueError, KeyError, TypeError):
            reason = f"error {reply.status_code}"
        raise RuntimeError(f"The simulation computer said: {reason}")
    return reply


def wait_for(client, job, pause):
    """Ask now and then until the simulation ends. A short break in the network does no harm."""
    from httpx import TransportError

    heard = time.monotonic()
    while True:
        try:
            state = ask(client, "GET", f"/jobs/{job}").json()
        except TransportError as problem:
            if time.monotonic() - heard > PATIENCE:
                raise RuntimeError("Lost the connection to the simulation computer") from problem
        else:
            heard = time.monotonic()
            if state["state"] == "finished":
                return state["code"]
        time.sleep(pause)


def run_there(address, folder, program, cores, client=None, pause=0.5):
    """Send a simulation, wait for it, and put its results in the folder. Returns SU2's exit code."""
    from httpx import TransportError

    folder, parcel = Path(folder), io.BytesIO()
    with zipfile.ZipFile(parcel, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
        for path in files_to_send(folder):
            zipped.write(path, path.name)
    with client or connect(address) as client:
        try:
            job = ask(client, "POST", "/jobs", params={"program": program, "cores": cores},
                      content=parcel.getvalue()).json()["job"]  # fmt: skip
        except TransportError as problem:
            raise RuntimeError(f"Cannot reach the simulation computer at {address}") from problem
        try:
            code = wait_for(client, job, pause)
            results = ask(client, "GET", f"/jobs/{job}/files").content
            with zipfile.ZipFile(io.BytesIO(results)) as zipped:
                for name in zipped.namelist():
                    (folder / Path(name).name).write_bytes(zipped.read(name))
        finally:  # also stops it, if this script is stopped first
            try:
                client.delete(f"/jobs/{job}")
            except TransportError:
                pass
    return code
