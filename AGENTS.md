# AI Sudoku Solver

Greenfield project per `spec.md`: a web app that takes an uploaded image of a Sudoku puzzle, extracts the digits via computer vision (EasyOCR + template matching), lets the user click cells to fix misread digits, solves with a backtracking algorithm, and offers the solution in an interactive UI plus a downloadable text export.

## Current state

As of 2026-11-28 the repo contains **only `spec.md`** — no code, no manifest (package.json / pyproject.toml), no git repo, no CI. There are therefore no verified build/test/lint commands yet. Do not assume any tooling exists; when you scaffold the project, create the manifest and update this file with the real commands.

## Locked decisions (see PLAN.md; Brett approved 2026-11-28)

- FastAPI backend + vanilla JS frontend, Python 3.13 venv, runs on rpi5 LAN only.
- NO EasyOCR/PyTorch at runtime: grid via OpenCV + perspective warp, digits via tiny CNN exported to ONNX (`onnxruntime` CPU — arm64 cp313 wheel exists), template matching as cross-check for per-cell confidence.
- MVP = upload → recognize → solve → display + .txt export. Click-to-correct is phase 2.
- Track progress in KANBAN.md at every step; keep it truthful (Backlog/Ready/In Progress/Review/Done).

## Conventions

None observable yet (no code). Follow PLAN.md phase boundaries — each phase ends with its tests passing before the next starts.

## Pitfalls

- Not a git repo yet: `git init` before the first code commit so history starts clean.
- arm64 host (RPi5, 8GB-class): avoid dev deps that need large source builds; test installs before adding to requirements.
- `spec.md` is the requirements source — feature list there (drag & drop upload, multi-layer OCR, click-to-correct, backtracking solve, responsive UI, .txt export) defines the MVP; don't gold-plate beyond it.
