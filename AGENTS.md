# AI Sudoku Solver

Web app per `spec.md`: upload an image of a Sudoku puzzle, extract digits via OpenCV grid detection + a small CNN (ONNX), solve with backtracking, show the solution in an interactive UI, export as .txt.

## Commands (verified 2026-11-28)

- Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt` (runtime-only deps are `requirements.txt`, used by the Docker image)
- Docker: `docker compose up -d` pulls `l0cut15/sudoku-solver:latest` (amd64 + arm64) → port 8321 (override with `SUDOKU_PORT=...` or `.env`). Build from source: add `-f compose.yaml -f compose.build.yaml ... --build`. Publishing steps are in the README.
- Deployed: 10.10.11.11 `/containers/sudoku-solver` (git checkout, `.env` sets `SUDOKU_PORT=8124`); also the amd64 build host.
- Test: `.venv/bin/python -m pytest` (32 tests, ~3s)
- Run: `.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8321` → http://rpi5.local:8321
- Re-export the digit model: `train/` scripts (synthetic data → NumPy CNN → `model.onnx`); eval: `train/eval_accuracy.py` (results in `data/accuracy_pipeline.json`).

MVP, click-to-correct, Docker packaging and the UI polish are done (see KANBAN.md). Remaining backlog: none blocking. Scope is online images only (screenshots/web images); phone photos are out of scope. NPM is done by Brett outside this repo.

## Locked decisions (see PLAN.md; Brett approved 2026-11-28)

- FastAPI backend + vanilla JS frontend, Python 3.13 venv, runs on rpi5 LAN only.
- NO EasyOCR/PyTorch at runtime: grid via OpenCV + perspective warp, digits via tiny CNN exported to ONNX (`onnxruntime` CPU — arm64 cp313 wheel exists), template matching as cross-check for per-cell confidence.
- MVP = upload → recognize → solve → display + .txt export. Click-to-correct (phase 2) shipped.
- Track progress in KANBAN.md at every step; keep it truthful (Backlog/Ready/In Progress/Review/Done).

## Conventions

- One module per pipeline stage in `app/` (`grid.py` → `recognize.py` → `solver.py`, `main.py` = FastAPI shell; both solve endpoints build their JSON via `_solve_response`); tests mirror modules (`tests/test_grid.py` etc.) plus `test_smoke.py` and `test_screenshots.py` as regression guards.
- `train/` scripts run as modules: `.venv/bin/python -m train.dataset` / `train.train_digits` / `train.eval_accuracy`.
- One git commit per unit of verified work; KANBAN.md card updated in the same commit; commit messages are `Phase: summary` (e.g. `P2: OpenCV grid detection, ...`).

## Pitfalls

- The serving process must stay torch-free (`import app.main` must not pull torch — `tests/test_smoke.py` enforces). Digit model is ONNX + NumPy; do not "modernize" it to PyTorch.
- `model.onnx` and `data/accuracy_pipeline.json` are generated artifacts — regenerate via `train/`, don't hand-edit.
- Tilted/vignetted phone photos fail grid detection (HTTP 422 "no Sudoku grid found"): accepted, out of scope. Screenshots must keep working in both light and dark mode: `tests/test_screenshots.py` guards this.
- App screenshots draw thin cell lines very faintly; `_has_grid_lines` relies on the thick 3x3 box lines for those. Do not tighten the line gate without running the screenshot tests.
- uvicorn runs without --reload: restart the server after code changes or it keeps serving the old code. Before assuming your change "didn't work", check `ss -ltnp | grep 8321` — stale uvicorn instances from earlier sessions squat the port and a new launch silently fails to bind.
- `/api/solve-grid` returns 405 "Method Not Allowed" when served by an OLD process without the route — same root cause as above.
- Digits are 1–9 only; empty cells are blanks, not the digit 0 (in API grids `0` encodes a blank).
- `solver.solve` raises `SolverTimeout` past `MAX_NODES` (200k, ~0.7 s on rpi5); the API maps it to `timed_out: true`. Don't remove the budget: sparse duplicate-free grids otherwise run for minutes and block the server.
- Frontend is one file (`static/index.html`, no build). Keep the element IDs (`picker`, `puzzle`, `solution`, `download`, `status`) and the `window.__app` hook stable; browser e2e checks drive them.
- Docker: the container also publishes 8321, so it collides with a dev uvicorn; use `SUDOKU_PORT=...`. The image bakes in the code, so rebuild (`--build`) after changes, and re-publish for the deployed host to see them. Only `app/`, `static/`, `data/model.onnx` and `requirements.txt` go in (`.dockerignore` is an allowlist); add new runtime files there.
- Headless Chromium on rpi5: `/usr/bin/chromium` (wrapper script) hangs; call `/usr/lib/chromium/chromium` directly. In agent sessions (2026-11-28) Chromium could not reach any HTTP server, even localhost with the sandbox off; load `static/index.html` via `file://` and stub `fetch` instead.
