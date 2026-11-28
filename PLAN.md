# Build Plan — AI Sudoku Solver

Decision record and phase history. Status lives in `KANBAN.md`; how to run it
lives in `README.md`.

## Locked decisions (Brett, 2026-11-28)

- **Stack:** FastAPI backend + vanilla JS frontend, Python 3.13, on rpi5, LAN only (`http://rpi5.local:8321`).
- **Recognition:** OpenCV grid detection + perspective warp → 81 cell crops → small CNN digit classifier (1–9; blanks detected separately by connected components), exported to ONNX and run with `onnxruntime` CPU (arm64 cp313 wheel verified). Template matching within the image is a cross-check that feeds a per-cell confidence. **No EasyOCR/PyTorch at runtime**, a deliberate deviation from `spec.md` that keeps the Pi image small. A CNN beats template matching alone on accuracy (comparative studies; Arm's RPi learning path uses the same ONNX pipeline).
- **MVP:** upload → grid/OCR → solve → interactive grid display + `.txt` export.
- **Scope:** online images only (screenshots, web images). Phone photos of printed puzzles are out of scope; no further work on the newspaper-photo gap.
- **Tracking:** `KANBAN.md` in the repo, updated with every commit.
- **Out of repo:** reverse proxy via Nginx Proxy Manager (Brett).

## Phases

| Phase | Scope | Status |
|---|---|---|
| P0 | git, venv, FastAPI skeleton, `app/` package, pytest | Done |
| P1 | Backtracking solver (stdlib) + unit tests | Done |
| P2 | Grid detection (contours + warp), 81-cell extraction | Done |
| P3 | Synthetic digit dataset, NumPy CNN → `model.onnx`, confidence cross-check | Done |
| P4 | `POST /api/solve`, drag & drop UI, `.txt` export | Done |
| P5 | End-to-end verification on rpi5 with real images; screenshot (light/dark) support | Done |
| P6 | Click-to-correct (`/api/solve-grid`, auto re-solve) | Done |
| P7 | Review pass: solver search budget, Docker packaging, UI polish, docs cleanup | Done |
