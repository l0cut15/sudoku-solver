# KANBAN — AI Sudoku Solver

| Card | Phase | Status | Notes |
|---|---|---|---|
| Spec + decisions locked | — | Done | PLAN.md (FastAPI, CNN+ONNX, LAN MVP) |
| P0 Setup: git, venv, FastAPI skeleton, pytest | P0 | Done | venv .venv, deps incl. opencv-headless/onnxruntime (no torch); 3 smoke tests green |
| P1 Backtracking solver + unit tests | P1 | Done | MRV backtracking, stdlib only; easy/hard/unsolvable/empty/invalid tests green |
| P2 Grid detection + perspective warp + cell crops | P2 | Done | contour+quad with boundary-ink scoring, minAreaRect fallback, global Otsu cells; passes rotate/persp/noise/size variants |
| P3 CNN digit model → ONNX + confidence cross-check | P3 | Done | NumPy-written CNN (gradcheck passed, no torch anywhere), 99.95%/100% digit acc on train/held-out synthetic digits; exported ONNX (parity 1.8e-7); template-match cross-check + confidence in app/recognize.py; pipeline: 99.3% per-cell synth (12 imgs), 100% on 2 real printed puzzles, newspaper photo NOT detected (honest gap, see README) |
| P4 API `/api/solve` + drag-drop UI + .txt export | P4 | Done | POST /api/solve returns puzzle/solution/confidences/low_confidence; vanilla-JS drag-drop page, yellow border on low-conf cells, client-side .txt download; 23 tests green |
| P5 End-to-end verify on rpi5 with real images | P5 | Done | uvicorn 0.0.0.0:8321 live-verified: GET / 200, curl -F wiki_puzzle.png & handwritten.jpg -> 200 with valid+consistent solution (120/94 ms), newspaper photo -> honest 422 'no grid'; torch absent at import; requirements.txt + README with exact verified commands. Accuracy: 99.28% per-cell synth (12 held-out imgs), 100%/100% on 2 real printed images, tilted newspaper photo NOT detected (real gap, first post-MVP item) |
| Fix: app screenshots (dark mode, faint cell lines) rejected as 'no grid' | P5+ | Done | 2026-11-28: grid.py tries both polarities; line gate also accepts strong interior box lines (1/3, 2/3) when thin cell lines are too faint. Both sample/ screenshots: 81/81 cells correct, solved; regression tests in tests/test_screenshots.py (samples moved to tests/data/). |
| Phase 2: click-to-correct cells | P6 | Done | 2026-11-28: puzzle cells clickable -> inline digit picker (1-9/clear); edit POSTs new /api/solve-grid, re-solves automatically, edited cells get teal border + clear low-conf flag, contradiction edits show error and disable export. 5 API tests (tests/test_solve_grid.py, 30 total); real-browser e2e: upload->bad edit->fix->re-solve verified via CDP |
| Review fix: solver hang on adversarial grids | P7 | Done | 2026-11-28: sparse duplicate-free grids made /api/solve-grid run for minutes. Solver rewritten with bitmask MRV (Arto Inkala puzzle 58 ms) + 200k-node budget -> `timed_out: true` in ~0.7 s; /api/solve now runs in the threadpool (was blocking the event loop). 2 regression tests (32 total). |
| Docker packaging | P7 | Done | 2026-11-28: python:3.13-slim image (384 MB, arm64), runtime deps only (requirements.txt split from requirements-dev.txt), non-root, read-only rootfs, HEALTHCHECK on /api/health, compose.yaml. Verified in container: 4 real images solved, newspaper -> 422, health=healthy, torch absent. |
| Phase 2: serve behind NPM | P6 | Out of scope | Brett handles NPM outside this repo (2026-11-28) |
| Phone-photo detection (newspaper gap) | — | Out of scope | Online images only (2026-11-28) |
