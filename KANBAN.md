# KANBAN — AI Sudoku Solver

| Card | Phase | Status | Notes |
|---|---|---|---|
| Spec + decisions locked | — | Done | PLAN.md (FastAPI, CNN+ONNX, LAN MVP) |
| P0 Setup: git, venv, FastAPI skeleton, pytest | P0 | Done | venv .venv, deps incl. opencv-headless/onnxruntime (no torch); 3 smoke tests green |
| P1 Backtracking solver + unit tests | P1 | Done | MRV backtracking, stdlib only; easy/hard/unsolvable/empty/invalid tests green |
| P2 Grid detection + perspective warp + cell crops | P2 | Done | contour+quad with boundary-ink scoring, minAreaRect fallback, global Otsu cells; passes rotate/persp/noise/size variants |
| P3 CNN digit model → ONNX + confidence cross-check | P3 | In Progress | |
| P4 API `/api/solve` + drag-drop UI + .txt export | P4 | Backlog | |
| P5 End-to-end verify on rpi5 with real images | P5 | Backlog | |
| Phase 2: click-to-correct cells | P6 | Backlog | |
| Phase 2: serve behind NPM | P6 | Backlog | |
