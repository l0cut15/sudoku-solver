"""Regression tests: real app screenshots (light and dark mode) whose thin
cell lines are too faint for the full 10-line gate. Both used to fail with
HTTP 422 "no Sudoku grid found"."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.recognize import DEFAULT_MODEL

DATA = Path(__file__).parent / "data"

pytestmark = pytest.mark.skipif(
    not DEFAULT_MODEL.exists(), reason="run train.train_digits first")

client = TestClient(app)

GROUND_TRUTH = {
    "screenshot_dark.png": [
        "35..2..6.", "419.....3", "..63..495",
        "..21..9.6", ".65..2.31", "13....8.4",
        ".83..4...", "6...5..48", ".24..85.9",
    ],
    "screenshot_light.png": [
        "47....2.6", "8....6.4.", "9...45.71",
        "...2.4.8.", "3426879..", ".6..1.4..",
        ".3...2.98", "6...791..", "2..538.6.",
    ],
}


def _grid(rows):
    return [[0 if ch == "." else int(ch) for ch in row] for row in rows]


@pytest.mark.parametrize("name", sorted(GROUND_TRUTH))
def test_screenshot_reads_and_solves(name):
    with open(DATA / name, "rb") as fh:
        r = client.post("/api/solve",
                        files={"file": (name, fh, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["puzzle"] == _grid(GROUND_TRUTH[name])
    assert body["valid"] is True
    assert body["solution"] is not None
    assert body["low_confidence"] == []
