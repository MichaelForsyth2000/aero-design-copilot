"""One shared password in front of a server, checked before anything else happens."""

import base64
import binascii
import os
import secrets
from pathlib import Path

USER = "aero"
OPEN = "/api/health"  # says only that the server is running, so Docker can check on it


def find_password():
    """From AERO_PASSWORD, or a file named by AERO_PASSWORD_FILE. None if neither is set."""
    if file := os.environ.get("AERO_PASSWORD_FILE"):
        password = Path(file).read_text().strip()
    elif "AERO_PASSWORD" in os.environ:
        password = os.environ["AERO_PASSWORD"].strip()
    else:
        return None
    if len(password) < 12:  # an empty or short one is a mistake, not a choice
        raise ValueError("the password needs at least 12 characters")
    return password


class Login:
    """Turns away every request without the password. The browser asks for it by itself."""

    def __init__(self, app, password):
        self.app, self.expected = app, f"{USER}:{password}".encode()

    def allowed(self, scope):
        kind, _, code = dict(scope["headers"]).get(b"authorization", b"").partition(b" ")
        try:
            given = base64.b64decode(code, validate=True)
        except binascii.Error:
            return False
        # Takes the same time however much of the password is right, so timing gives no hints
        return kind.lower() == b"basic" and secrets.compare_digest(given, self.expected)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan" or scope.get("path") == OPEN or self.allowed(scope):
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return await send({"type": "websocket.close", "code": 1008})
        headers = [(b"www-authenticate", b'Basic realm="Aero design copilot", charset="UTF-8"'),
                   (b"content-type", b"application/json")]  # fmt: skip
        await send({"type": "http.response.start", "status": 401, "headers": headers})
        await send({"type": "http.response.body", "body": b'{"detail": "log in first"}'})


def protect(app):
    """Add the health check, and the login if a password has been set."""

    @app.get(OPEN)
    def health():
        return {"running": True}

    if (password := find_password()) is not None:
        app.add_middleware(Login, password=password)
    return app
