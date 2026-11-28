# AI Sudoku Solver

Web app per `spec.md`: upload an image of a Sudoku puzzle, extract digits via OpenCV grid detection + a small CNN (ONNX), solve with backtracking, show the solution in an interactive UI, export as .txt.

## Commands (verified 2026-11-28)

- Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Test: `.venv/bin/python -m pytest` (23 tests, ~2s)
- Run: `.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8321` → http://rpi5.local:8321
- Re-export the digit model: `train/` scripts (synthetic data → NumPy CNN → `model.onnx`); eval: `train/eval_accuracy.py` (results in `data/accuracy_pipeline.json`).

MVP is built (commits P0–P5, see KANBAN.md). Phase 2 backlog: click-to-correct, NPM.

## Locked decisions (see PLAN.md; Brett approved 2026-11-28)

- FastAPI backend + vanilla JS frontend, Python 3.13 venv, runs on rpi5 LAN only.
- NO EasyOCR/PyTorch at runtime: grid via OpenCV + perspective warp, digits via tiny CNN exported to ONNX (`onnxruntime` CPU — arm64 cp313 wheel exists), template matching as cross-check for per-cell confidence.
- MVP = upload → recognize → solve → display + .txt export. Click-to-correct is phase 2.
- Track progress in KANBAN.md at every step; keep it truthful (Backlog/Ready/In Progress/Review/Done).

## Conventions

None observable yet (no code). Follow PLAN.md phase boundaries — each phase ends with its tests passing before the next starts.

## Pitfalls

- The serving process must stay torch-free (`import app.main` must not pull torch — `tests/test_smoke.py` enforces). Digit model is ONNX + NumPy; do not "modernize" it to PyTorch.
- `model.onnx` and `data/accuracy_pipeline.json` are generated artifacts — regenerate via `train/`, don't hand-edit.
- Tilted/vignetted phone photos of newspaper puzzles fail grid detection (HTTP 422 "no Sudoku grid found"). Printed scans and screenshots work. First post-MVP fix: CLAHE preprocessing / Hough quad fallback.
- Digits are 1–9 only; empty cells are blanks, not the digit 0.
