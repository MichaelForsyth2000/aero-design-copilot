import numpy as np
import pandas as pd
import pytest
import vtk
from fastapi.testclient import TestClient

from aero_copilot.api import SIZES, make_app
from aero_copilot.shape import CarShape, build_mesh
from aero_copilot.upload import to_polydata

LOW = [800, 250, 300, 160, 75, 26]
HIGH = [1200, 315, 500, 240, 246, 216]


@pytest.fixture(scope="module")
def cars():
    """Sixty made-up cars whose drag only depends on their width."""
    rng = np.random.default_rng(0)
    cars = pd.DataFrame(rng.uniform(LOW, HIGH, (60, 6)), columns=SIZES, index=range(1, 61))
    cars["slant_surface"] = np.hypot(cars["slant_length"], cars["slant_height"])
    cars["slant_angle"] = np.degrees(np.arctan2(cars["slant_height"], cars["slant_length"]))
    cars["cd"] = cars["width"] / 1000
    cars["cl"] = 0.1 - cars["height"] / 1000
    return cars


@pytest.fixture(scope="module")
def client(cars):
    return TestClient(make_app(cars))


def test_page_gets_every_car_and_the_slider_limits(client, cars):
    reply = client.get("/api/cars").json()
    assert len(reply["cars"]) == 60
    assert reply["limits"]["width"]["min"] == round(cars["width"].min())


def test_prediction_for_a_known_car(client, cars):
    reply = client.post("/api/predict", json=cars.loc[7, SIZES].to_dict()).json()
    assert reply["closest_car"] == 7
    assert reply["cd"] == pytest.approx(cars.loc[7, "cd"], abs=0.005)
    assert len(reply["vertices"]) % 3 == 0
    assert max(reply["triangles"]) == len(reply["vertices"]) // 3 - 1


def test_impossible_shape_gets_a_clear_message(client, cars):
    shape = cars.loc[7, SIZES].to_dict() | {"slant_height": 400}
    reply = client.post("/api/predict", json=shape)
    assert reply.status_code == 422
    assert "slope" in reply.json()["detail"]


def test_airflow_is_sent_as_plain_numbers(client, monkeypatch):
    wind = np.ones((3, 4, 2), dtype="float32")
    monkeypatch.setattr("aero_copilot.api.load_airflow", lambda run: wind)
    reply = client.get("/api/airflow/7")
    np.testing.assert_array_equal(np.frombuffer(reply.content, "<f4"), wind.ravel())
    assert client.get("/api/airflow/900").status_code == 404


def test_failed_airflow_download_gets_a_clear_message(client, monkeypatch):
    def offline(run):
        raise OSError("no internet")

    monkeypatch.setattr("aero_copilot.api.load_airflow", offline)
    reply = client.get("/api/airflow/7")
    assert reply.status_code == 502
    assert "download" in reply.json()["detail"]


def test_prediction_comes_with_a_range_and_a_warning(client, cars):
    known = client.post("/api/predict", json=cars.loc[7, SIZES].to_dict()).json()
    assert known["cd_range"][0] < known["cd"] < known["cd_range"][1]
    assert not known["unusual"]
    corner = dict(zip(SIZES, [800, 315, 300, 240, 246, 216]))
    assert client.post("/api/predict", json=corner).json()["unusual"]


def test_pressure_is_sent_once_the_network_is_trained(client, cars):
    sizes = cars.loc[7, SIZES].to_dict()
    assert client.post("/api/predict", json=sizes).json()["pressure"] is None

    def network(vertices, triangles):
        height = vertices[triangles].reshape(-1, 3)[:, 2]  # pretend pressure is the height
        return height, 0.3, 0.1

    reply = TestClient(make_app(cars, network)).post("/api/predict", json=sizes).json()
    assert len(reply["pressure"]) == len(reply["triangles"])
    assert max(reply["pressure"]) == pytest.approx(0.05 + sizes["height"] / 1000, abs=0.001)


def test_uploaded_files(cars, tmp_path):
    def network(vertices, triangles):
        return np.zeros(triangles.size), 0.3, 0.1

    def stl(vertices, triangles):
        writer = vtk.vtkSTLWriter()
        writer.SetFileName(str(tmp_path / "shape.stl"))
        writer.SetInputData(to_polydata(vertices, triangles))
        writer.Write()
        return (tmp_path / "shape.stl").read_bytes()

    client = TestClient(make_app(cars, network))
    vertices, triangles = build_mesh(CarShape(1000, 280, 400, 200, 160, 120))

    known = client.post("/api/upload?name=car.stl", content=stl(vertices, triangles)).json()
    assert known["sizes"]["width"] == pytest.approx(400, abs=1)
    assert known["guess"] is None

    # Twice as wide as any simulated car
    wide = client.post("/api/upload?name=wide.stl", content=stl(vertices * [1, 2, 1], triangles)).json()
    assert wide["sizes"] is None
    assert wide["guess"]["cd"] == 0.3
    assert "outside" in wide["guess"]["reason"] or "away" in wide["guess"]["reason"]

    bad = client.post("/api/upload?name=notes.txt", content=b"hello")
    assert bad.status_code == 422
    assert "STL" in bad.json()["detail"]


def test_improving_and_saving_a_car(client, cars):
    sizes = cars.loc[7, SIZES].to_dict()
    found = client.post("/api/improve", json=sizes).json()
    assert found["after"] < found["before"]
    assert found["sizes"]["width"] < sizes["width"]  # the made-up drag only depends on width

    reply = client.get("/api/save/car.stl", params=sizes)
    assert reply.headers["content-disposition"] == 'attachment; filename="car.stl"'
    assert len(reply.content) > 10_000
    assert client.get("/api/save/car.obj", params=sizes).status_code == 404
