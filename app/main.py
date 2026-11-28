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

from app import solver
from app.grid import detect_board
from app.recognize import LOW_CONF, DEFAULT_MODEL, recognize

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD = 12 * 1024 * 1024  # 12 MB

app = FastAPI(title="AI Sudoku Solver", version="0.1.0")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_present": DEFAULT_MODEL.exists()}


@app.post("/api/solve")
async def solve(file: UploadFile = File(...)):
    """Image -> grid detect -> recognise -> solve. JSON with puzzle,
    solution, per-cell confidences."""
    t0 = time.perf_counter()
    data = await file.read()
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

    valid = solver.is_valid(grid)
    solution = None
    if valid:
        solution = solver.solve(grid)

    low = [[r, c] for r in range(9) for c in range(9)
           if conf[r][c] < LOW_CONF]
    return {
        "puzzle": values,
        "valid": valid,
        "solution": solution,
        "confidences": conf,
        "low_confidence": low,
        "blank_count": sum(v == 0 for row in values for v in row),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000),
    }


# Static frontend (mounted last so /api/* wins).
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
