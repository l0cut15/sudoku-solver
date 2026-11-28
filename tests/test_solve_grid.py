"""P6 click-to-correct: POST /api/solve-grid re-solves user-edited grids."""
import copy
import time

from fastapi.testclient import TestClient

from app.main import app
from app import solver

# Wikipedia example puzzle (0 = blank)
PUZZLE = solver.parse_string(
    "530070000" "600195000" "098000060"
    "800060003" "400803001" "700020006"
    "060000280" "000419005" "000080079")


def client():
    return TestClient(app)


def test_solve_grid_valid():
    resp = client().post("/api/solve-grid", json={"puzzle": PUZZLE})
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is True
    assert data["solution"] is not None
    assert solver.is_solved(data["solution"])
    # givens untouched
    for r in range(9):
        for c in range(9):
            if PUZZLE[r][c]:
                assert data["solution"][r][c] == PUZZLE[r][c]
    # shape mirrors /api/solve
    assert set(data) == {"puzzle", "valid", "solution", "timed_out",
                         "confidences", "low_confidence", "blank_count",
                         "elapsed_ms"}
    assert data["timed_out"] is False
    assert data["low_confidence"] == []
    # confidences: 1.0 on givens, 0.0 where the solver fills
    for r in range(9):
        for c in range(9):
            expect = 1.0 if PUZZLE[r][c] else 0.0
            assert data["confidences"][r][c] == expect


def test_solve_grid_user_correction_changes_solution():
    edited = copy.deepcopy(PUZZLE)
    edited[0][1] = 0          # clear a given — still solvable
    resp = client().post("/api/solve-grid", json={"puzzle": edited})
    data = resp.json()
    assert data["valid"] is True
    assert data["solution"] is not None
    assert data["blank_count"] == sum(v == 0 for row in edited for v in row)


def test_solve_grid_contradiction_is_reported_not_solved():
    bad = copy.deepcopy(PUZZLE)
    bad[0][1] = 5             # duplicates the 5 in row 0
    resp = client().post("/api/solve-grid", json={"puzzle": bad})
    assert resp.status_code == 200      # mirrors /api/solve: read fine, invalid
    data = resp.json()
    assert data["valid"] is False
    assert data["solution"] is None


def test_solve_grid_empty_grid_solves():
    resp = client().post("/api/solve-grid",
                         json={"puzzle": [[0] * 9 for _ in range(9)]})
    data = resp.json()
    assert data["valid"] is True
    assert solver.is_solved(data["solution"])


def test_solve_grid_rejects_bad_shapes():
    c = client()
    assert c.post("/api/solve-grid", json={"puzzle": [[0] * 9] * 8}).status_code == 422
    assert c.post("/api/solve-grid",
                  json={"puzzle": [[0] * 8 for _ in range(9)]}).status_code == 422
    too_big = copy.deepcopy(PUZZLE)
    too_big[4][4] = 10
    assert c.post("/api/solve-grid", json={"puzzle": too_big}).status_code == 422
    assert c.post("/api/solve-grid", json={"puzzle": [[0] * 9] * 9,
                                           "junk": 1}).status_code == 200  # extra keys ignored
    assert c.post("/api/solve-grid",
                  json={"puzzle": [["x"] * 9 for _ in range(9)]}).status_code == 422


# Sparse duplicate-free grid the solver cannot settle quickly (> 2 min
# unbounded); the search budget must cut it off instead of hanging the server.
ADVERSARIAL = solver.parse_string(
    ".....5.8....6.1.43..........1.5........1.6...3......."
    "553.....61........4.........")


def test_solve_grid_adversarial_grid_times_out_fast():
    t0 = time.time()
    resp = client().post("/api/solve-grid", json={"puzzle": ADVERSARIAL})
    assert time.time() - t0 < 5.0
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is True
    assert data["solution"] is None
    assert data["timed_out"] is True
