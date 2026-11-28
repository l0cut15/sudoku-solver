# Build Plan — AI Sudoku Solver

Decisions locked with Brett (2026-11-28):
- Stack: FastAPI backend + vanilla JS frontend, Python venv on rpi5, LAN only (`http://rpi5.local:<PORT>`).
- Recognition (researched): OpenCV grid detect + perspective warp → 81 cell crops → small CNN digit classifier (1–9; blanks detected separately by cell ink/connected-components) exported to ONNX, run via `onnxruntime` CPU (arm64 wheel verified for py3.13). No EasyOCR/PyTorch at runtime. Template matching within the image as cross-check → per-cell confidence score. CNN-over-template match wins accuracy (comparative studies; Arm RPi learning path uses same ONNX pipeline).
- MVP = upload → grid/OCR → solve → interactive grid display + .txt export. Click-to-correct shipped 2026-11-28 (click any cell → pick digit → auto re-solve via /api/solve-grid).
- Kanban: KANBAN.md in repo, updated at every step.

## Phases

- P0 Setup: `git init`, venv, FastAPI skeleton, project layout (`app/` package), pytest wired.
- P1 Solver: backtracking solver in pure stdlib + pytest unit tests (easy/hard/unsolvable/empty grids).
- P2 CV: grid detection (contours + perspective warp) and 81-cell extraction; tolerance for photos taken at an angle.
- P3 Recognition: generate synthetic multi-font digit dataset, train tiny CNN (few conv layers, CPU, minutes), export `model.onnx`; ONNX inference + blank detection + template-match cross-check → confidence per cell.
- P4 API + frontend: `POST /api/solve` (image → puzzle, solution, confidences); single-page UI with drag & drop upload, grid render, solution view, .txt download; responsive.
- P5 Verify: run on rpi5 LAN port, end-to-end test with 2–3 real sudoku images (newspaper-style + screen screenshot), pytest green, record results in KANBAN.md.

## Phase 2 (backlog)
- Click-to-correct cells for misread digits, re-solve button.
- ~~Optional: serve behind NPM (sudoko.lan.zeroart.net).~~ Brett handles this outside the repo (2026-11-28).

## Scope (2026-11-28)
- Input is online images only (screenshots, web images). Phone photos of printed puzzles are out of scope; no further work on the newspaper-photo gap.
