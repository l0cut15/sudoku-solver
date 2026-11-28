"""FastAPI application entrypoint.

Serves the single-page frontend from ./static and exposes POST /api/solve.
Importing this package must never pull in torch (verified by tests).
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="AI Sudoku Solver", version="0.1.0")


@app.get("/api/health")
def health():
    return {"status": "ok"}


# Static frontend (mounted last so /api/* wins).
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
