import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from aero_copilot.login import find_password, protect

PASSWORD = "a made-up password for tests"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("AERO_PASSWORD", PASSWORD)
    app = FastAPI()
    app.get("/secret")(lambda: "drag")
    return TestClient(protect(app))


def test_only_the_right_name_and_password_get_in(client):
    assert client.get("/secret", auth=("aero", PASSWORD)).json() == "drag"
    for login in [None, ("aero", "wrong"), ("someone", PASSWORD), ("aero", "")]:
        reply = client.get("/secret", auth=login)
        assert reply.status_code == 401
        assert reply.headers["www-authenticate"].startswith("Basic")
    for header in ["Basic not-base64!", "Basic", "Bearer abc", "Basic é".encode()]:
        assert client.get("/secret", headers={"Authorization": header}).status_code == 401


def test_even_missing_pages_need_the_password(client):
    assert client.get("/docs").status_code == client.get("/nothing").status_code == 401


def test_the_health_check_is_open(client):
    assert client.get("/api/health").json() == {"running": True}


def test_no_password_means_no_login(monkeypatch):
    monkeypatch.delenv("AERO_PASSWORD", raising=False)
    monkeypatch.delenv("AERO_PASSWORD_FILE", raising=False)
    app = FastAPI()
    app.get("/secret")(lambda: "drag")
    assert TestClient(protect(app)).get("/secret").status_code == 200


def test_the_password_can_come_from_a_file_but_not_be_short(monkeypatch, tmp_path):
    (tmp_path / "password").write_text(PASSWORD + "\n")
    monkeypatch.setenv("AERO_PASSWORD_FILE", str(tmp_path / "password"))
    assert find_password() == PASSWORD
    monkeypatch.delenv("AERO_PASSWORD_FILE")
    for short in ["", "hunter2"]:
        monkeypatch.setenv("AERO_PASSWORD", short)
        with pytest.raises(ValueError, match="12 characters"):
            find_password()
