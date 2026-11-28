"""P0 smoke tests: app imports, serves health, and imports no torch."""
import sys


def test_app_imports_without_torch():
    # Belt-and-braces: if anything imported torch earlier in the session,
    # this assertion fails loudly rather than silently passing.
    assert "torch" not in sys.modules, "torch must never be imported"
    import app.main  # noqa: F401
    assert "torch" not in sys.modules, "app package imported torch!"


def test_health_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_index_served():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
