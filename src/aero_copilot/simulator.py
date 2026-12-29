"""A server that runs SU2 for other computers, so simulations can have a machine of their own.

It takes the files for one simulation, runs it when enough cores are free, and hands back the
results. Start it with:
    uvicorn --factory aero_copilot.simulator:make_app --port 8002
"""

import io
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool

from aero_copilot.login import protect

GOOD_NAME = re.compile(r"[A-Za-z0-9_-]+\.(su2|cfg|csv)")
BIGGEST = 500_000_000  # bytes, for the parcel and for what is inside it
LONGEST = 2 * 3600  # seconds one simulation may take
KEPT = 3600  # seconds that finished results wait to be collected
MOST_JOBS = 20


def command(program, cores):
    """What to type to run SU2 when it is installed on this computer."""
    return (["mpirun", "-n", str(cores)] if cores > 1 else []) + [program, "run.cfg"]


class Cores:
    """Hands out this computer's cores, so that simulations queue up instead of slowing each other."""

    def __init__(self, count):
        self.count = self.free = count
        self.changed = threading.Condition()

    def take(self, wanted, given_up):
        """Wait for some cores. False if the job was called off while waiting."""
        with self.changed:
            self.changed.wait_for(lambda: self.free >= wanted or given_up())
            if given_up():
                return False
            self.free -= wanted
            return True

    def give_back(self, some):
        with self.changed:
            self.free += some
            self.changed.notify_all()

    def look_again(self):
        with self.changed:
            self.changed.notify_all()


class Job:
    def __init__(self, folder, sent, program, cores):
        self.folder, self.sent, self.program, self.cores = folder, sent, program, cores
        self.state, self.code, self.ended = "waiting", None, None
        self.process, self.called_off = None, False
        self.lock = threading.Lock()

    def run(self, cores):
        if cores.take(self.cores, lambda: self.called_off):
            try:
                self.simulate()
            finally:
                cores.give_back(self.cores)
        self.state, self.ended = "finished", time.monotonic()
        if self.called_off:
            shutil.rmtree(self.folder, ignore_errors=True)

    def simulate(self):
        with open(self.folder / "log.txt", "w") as log:
            with self.lock:
                if self.called_off:
                    return
                self.state = "running"
                try:
                    # Its own group, so that stopping it also stops the copies MPI starts
                    self.process = subprocess.Popen(
                        command(self.program, self.cores), cwd=self.folder, stdout=log, stderr=log,
                        start_new_session=True,
                    )  # fmt: skip
                except OSError as problem:
                    log.write(f"{self.program} could not start: {problem}\n")
                    self.code = 127
                    return
            try:
                self.code = self.process.wait(LONGEST)
            except subprocess.TimeoutExpired:
                self.stop()
                self.code = self.process.wait()
                log.write(f"\nStopped after {LONGEST / 3600:.0f} hours\n")

    def stop(self):
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)

    def call_off(self):
        with self.lock:
            self.called_off = True
            self.stop()

    def results(self):
        parcel = io.BytesIO()
        with zipfile.ZipFile(parcel, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
            for path in sorted(self.folder.iterdir()):
                if path.is_file() and path.name not in self.sent:
                    zipped.write(path, path.name)
        return parcel.getvalue()


def unpack(parcel, folder):
    """Save the files that were sent, after checking that they are only what SU2 needs."""
    try:
        with zipfile.ZipFile(io.BytesIO(parcel)) as zipped:
            files = zipped.infolist()
            names = [file.filename for file in files]
            if bad := [name for name in names if not GOOD_NAME.fullmatch(name)]:
                raise ValueError(f"{bad[0]} is not a file SU2 needs")
            if "run.cfg" not in names:
                raise ValueError("there is no run.cfg")
            if sum(file.file_size for file in files) > BIGGEST:
                raise ValueError("the files are too big")
            zipped.extractall(folder)
    except zipfile.BadZipFile as problem:
        raise ValueError("the files did not arrive in one piece") from problem
    return names


def make_app(count=None):
    count = count or int(os.environ.get("AERO_CORES") or os.cpu_count())
    place = os.environ.get("AERO_JOBS")  # a folder only this server uses, or the usual one if unset
    if place:
        for old in Path(place).glob("simulation_*"):  # from before a restart
            shutil.rmtree(old, ignore_errors=True)
    cores, jobs = Cores(count), {}
    app = FastAPI(title="Aero design copilot: simulations")

    def forget_old():
        for name, job in list(jobs.items()):
            if job.ended and time.monotonic() - job.ended > KEPT:
                shutil.rmtree(jobs.pop(name).folder, ignore_errors=True)

    def start(parcel, program, wanted):
        forget_old()
        if len(jobs) >= MOST_JOBS:
            raise HTTPException(503, "too many simulations are waiting, so try again later")
        folder = Path(tempfile.mkdtemp(prefix="simulation_", dir=place))
        try:
            sent = unpack(parcel, folder)
        except ValueError as problem:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(422, str(problem)) from problem
        # More cores than there are would only make it slower
        name, job = uuid4().hex, Job(folder, sent, program, min(wanted, count))
        jobs[name] = job
        threading.Thread(target=job.run, args=[cores], daemon=True).start()
        return {"job": name}

    def find(name):
        if name not in jobs:
            raise HTTPException(404, "there is no such simulation, so the server may have restarted")
        return jobs[name]

    @app.post("/jobs")
    async def send(request: Request, program: Literal["SU2_CFD", "SU2_CFD_AD"], cores: int = 1):
        if cores < 1:
            raise HTTPException(422, "a simulation needs at least one core")
        parcel = bytearray()
        async for part in request.stream():
            parcel += part
            if len(parcel) > BIGGEST:
                raise HTTPException(413, "the files are too big")
        return await run_in_threadpool(start, bytes(parcel), program, cores)

    @app.get("/jobs/{name}")
    def progress(name: str):
        job = find(name)
        return {"state": job.state, "code": job.code}

    @app.get("/jobs/{name}/files")
    def collect(name: str):
        job = find(name)
        if job.state != "finished":
            raise HTTPException(409, "it has not finished yet")
        return Response(job.results(), media_type="application/zip")

    @app.delete("/jobs/{name}")
    def forget(name: str):
        """Delete a simulation, and stop it if it is still running."""
        job = find(name)
        del jobs[name]
        if job.state == "finished":
            shutil.rmtree(job.folder, ignore_errors=True)
        else:
            job.call_off()
            cores.look_again()
        return {"deleted": name}

    return protect(app)
