"""The simulation server and the code that sends work to it, with a short script instead of SU2."""

import io
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from aero_copilot import simulator, su2
from aero_copilot.remote import run_there

PASSWORD = "a made-up password for tests"
LOGIN = ("aero", PASSWORD)
SOLVE = "echo solving; cp mesh.su2 surface_flow.vtu; echo done > history.csv"


@pytest.fixture
def pretend(monkeypatch, tmp_path):
    """Makes a server whose SU2 is a shell script."""
    monkeypatch.setenv("AERO_PASSWORD", PASSWORD)
    monkeypatch.setenv("AERO_JOBS", str(tmp_path))

    def server(script, cores=4):
        monkeypatch.setattr(simulator, "command", lambda program, count: ["sh", "-c", script])
        client = TestClient(simulator.make_app(cores))
        client.auth = LOGIN
        return client

    return server


@pytest.fixture
def case(tmp_path):
    folder = tmp_path / "case"
    folder.mkdir()
    (folder / "run.cfg").write_text("MESH_FILENAME= mesh.su2\n")
    (folder / "mesh.su2").write_text("a mesh")
    (folder / "private.txt").write_text("not for sending")
    return folder


def parcel(**files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as zipped:
        for name, text in files.items():
            zipped.writestr(name, text)
    return data.getvalue()


def send(client, files=None, cores=1):
    files = parcel(**(files or {"run.cfg": "", "mesh.su2": ""}))
    return client.post("/jobs", params={"program": "SU2_CFD", "cores": cores}, content=files)


def until(true, seconds=5):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.01)


def leftovers(tmp_path):
    return list(tmp_path.glob("simulation_*"))


def test_a_simulation_goes_there_and_back(pretend, case, tmp_path):
    client = pretend("ls > history.csv; " + "cp mesh.su2 surface_flow.vtu; echo solved")
    assert run_there("", case, "SU2_CFD", 2, client, pause=0.01) == 0
    assert (case / "surface_flow.vtu").read_text() == "a mesh"
    assert (case / "log.txt").read_text() == "solved\n"
    assert "private.txt" not in (case / "history.csv").read_text()
    assert not leftovers(tmp_path)  # nothing stays behind on the other computer


def test_su2_uses_the_other_computer_when_told_to(pretend, case, monkeypatch):
    client = pretend("echo no such mesh; exit 1")
    monkeypatch.setenv("AERO_SIMULATOR", "http://elsewhere")
    monkeypatch.setattr("aero_copilot.remote.connect", lambda address: client)
    with pytest.raises(RuntimeError, match="no such mesh"):
        su2.simulate(case, {"MESH_FILENAME": "mesh.su2"})


def test_everything_needs_the_password(pretend, case):
    client = pretend(SOLVE)
    client.auth = None
    assert send(client).status_code == 401
    with pytest.raises(RuntimeError, match="password"):
        run_there("", case, "SU2_CFD", 1, client)


def test_only_su2_files_are_accepted(pretend, tmp_path):
    client = pretend(SOLVE)
    for name in ["../run.cfg", "/etc/run.cfg", "a/run.cfg", "script.sh", ".profile"]:
        assert send(client, {"run.cfg": "", name: ""}).status_code == 422
    assert send(client, {"mesh.su2": ""}).status_code == 422
    assert client.post("/jobs?program=SU2_CFD", content=b"not a zip").status_code == 422
    assert client.post("/jobs?program=rm", content=parcel(**{"run.cfg": ""})).status_code == 422
    assert send(client, cores=0).status_code == 422
    assert not leftovers(tmp_path)


def test_simulations_wait_for_free_cores(pretend, tmp_path):
    client = pretend("until [ -e ../go ]; do sleep 0.01; done", cores=4)
    first, second, small = [send(client, cores=n).json()["job"] for n in (3, 99, 1)]
    state = lambda job: client.get(f"/jobs/{job}").json()["state"]  # noqa: E731
    until(lambda: state(first) == "running")
    assert state(second) == "waiting"  # wants every core
    assert client.get(f"/jobs/{first}/files").status_code == 409
    (tmp_path / "go").touch()
    for job in (first, second, small):
        until(lambda job=job: state(job) == "finished")


def test_calling_off_a_simulation_stops_it_and_frees_its_cores(pretend, tmp_path):
    client = pretend("sleep 60 & wait", cores=1)
    running = send(client).json()["job"]
    until(lambda: client.get(f"/jobs/{running}").json()["state"] == "running")
    waiting, last = send(client).json()["job"], send(client).json()["job"]
    client.delete(f"/jobs/{waiting}")
    client.delete(f"/jobs/{running}")
    until(lambda: client.get(f"/jobs/{last}").json()["state"] == "running")
    client.delete(f"/jobs/{last}")
    until(lambda: not leftovers(tmp_path))
    assert client.get(f"/jobs/{last}").status_code == 404


def test_a_missing_su2_is_reported(monkeypatch, pretend, case):
    client = pretend(SOLVE)
    monkeypatch.setattr(simulator, "command", lambda *args: ["no-such-program"])
    assert run_there("", case, "SU2_CFD", 1, client, pause=0.01) == 127
    assert "could not start" in (case / "log.txt").read_text()


def test_an_unreachable_computer_gets_a_clear_message(case, monkeypatch):
    monkeypatch.setenv("AERO_PASSWORD", PASSWORD)
    with pytest.raises(RuntimeError, match="Cannot reach"):
        run_there("http://127.0.0.1:9", case, "SU2_CFD", 1)

