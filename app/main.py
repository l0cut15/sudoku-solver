"""FastAPI application entrypoint.

Serves the single-page frontend from ./static and exposes POST /api/solve.
Importing this package must never pull in torch (verified by tests).
"""
from pathlib import Path
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import solver
from app.grid import detect_board
from app.recognize import LOW_CONF, DEFAULT_MODEL, recognize

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD = 12 * 1024 * 1024  # 12 MB

app = FastAPI(title="AI Sudoku Solver", version="0.1.0")


def _solve_response(grid, conf, low, t0) -> dict:
    """Shared JSON shape for /api/solve and /api/solve-grid.

    timed_out=True means the search budget ran out (almost always a misread
    or mistyped digit making the grid unsolvable); solution is then None.
    """
    valid = solver.is_valid(grid)
    solution, timed_out = None, False
    if valid:
        try:
            solution = solver.solve(grid)
        except solver.SolverTimeout:
            timed_out = True
    return {
        "puzzle": grid,
        "valid": valid,
        "solution": solution,
        "timed_out": timed_out,
        "confidences": conf,
        "low_confidence": low,
        "blank_count": sum(v == 0 for row in grid for v in row),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000),
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "model_present": DEFAULT_MODEL.exists()}


@app.post("/api/solve")
def solve(file: UploadFile = File(...)):
    """Image -> grid detect -> recognise -> solve. JSON with puzzle,
    solution, per-cell confidences.

    Plain `def` (not async) so FastAPI runs the CPU-bound CV + solver work
    in its threadpool instead of blocking the event loop.
    """
    t0 = time.perf_counter()
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "image too large (max 12 MB)")
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image")
    if min(img.shape[:2]) < 120:
        raise HTTPException(400, "image too small to contain a puzzle")

    board = detect_board(img)
    if board is None:
        raise HTTPException(422, "no Sudoku grid found in image")

    values, conf = recognize(board)
    try:
        grid = solver.parse_string(
            "".join(str(v) for row in values for v in row))
    except ValueError:          # pragma: no cover - values are 0..9
        raise HTTPException(500, "internal: bad recognised grid")

    low = [[r, c] for r in range(9) for c in range(9)
           if conf[r][c] < LOW_CONF]
    return _solve_response(grid, conf, low, t0)


class GridPayload(BaseModel):
    puzzle: list[list[int]]


@app.post("/api/solve-grid")
def solve_grid(payload: GridPayload):
    """Re-solve a user-corrected grid (click-to-correct in the UI).

    Same response shape as /api/solve. All cells are user-confirmed, so
    low_confidence is empty; confidences are 1.0 for givens, 0.0 for cells
    the solver fills (keeps the UI's given-vs-filled styling working).
    """
    t0 = time.perf_counter()
    g = payload.puzzle
    if (len(g) != 9
            or any(len(row) != 9 or any(v not in range(10) for v in row)
                   for row in g)):
        raise HTTPException(422, "puzzle must be a 9x9 array of ints 0-9")

    conf = [[1.0 if g[r][c] else 0.0 for c in range(9)] for r in range(9)]
    return _solve_response(g, conf, [], t0)


# Static frontend (mounted last so /api/* wins).
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
