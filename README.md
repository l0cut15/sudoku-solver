# AI Sudoku Solver

Upload a photo/scan of a Sudoku puzzle → the server detects the grid,
reads the digits, solves it with backtracking, and shows the solution
with a downloadable `.txt`. Runs on rpi5, LAN only.

## Verified commands (rpi5, Python 3.13.5, 2026-11-28)

```bash
# 1. Create the venv (system python3 is 3.13.5 on rpi5)
python3 -m venv .venv

# 2. Install pinned dependencies
.venv/bin/pip install -r requirements.txt

# 3. Run the test suite  → all tests pass (~2s)
.venv/bin/python -m pytest

# 4. Run the server (LAN-visible)
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8321
# open http://rpi5.local:8321
```

Optional (re)build of the digit model and the accuracy harness:

```bash
.venv/bin/python -m train.dataset      # render synthetic digit set
.venv/bin/python -m train.train_digits # train CNN (~1 min) -> data/model.onnx
.venv/bin/python -m train.eval_accuracy# -> data/accuracy_pipeline.json
```

## How it works

- **Grid** (`app/grid.py`): OpenCV contours → plausible-quad candidates
  ranked by boundary-ink coverage → perspective warp to 450×450.
  A candidate must show real grid-line structure (Otsu *and* adaptive
  threshold line scores), which also rejects random-noise / non-puzzle
  uploads with HTTP 422.
- **Cells** (`app/grid.py`): 81 crops, global Otsu binarisation,
  connected-component blank detection.
- **Digits** (`app/recognize.py`): tiny CNN (conv8→conv16→fc48→9, ~60k
  params) written from scratch in NumPy (`train/cnn_numpy.py`, gradient
  checked against finite differences), trained on synthetic multi-font
  digits, exported to ONNX and served with `onnxruntime` CPU.
  **No torch and no EasyOCR anywhere** — `tests/test_smoke.py` asserts
  `torch not in sys.modules` after importing the app, and the serving
  process never imports torch (verified live). A template-matching
  cross-check within each puzzle blends into a per-cell confidence;
  cells below 0.75 are flagged (`low_confidence`) and drawn with a
  yellow border in the UI.
- **Solver** (`app/solver.py`): pure-stdlib backtracking with
  most-constrained-variable ordering.
- **Frontend** (`static/index.html`): vanilla JS drag & drop, grid +
  solution tables, client-side `.txt` download. Click-to-correct: click
  any puzzle cell → pick 1–9 or clear → auto re-solve via
  `/api/solve-grid`; edits get a teal border, contradictory edits are
  reported and export is disabled until fixed.

## API

`POST /api/solve` (multipart `file`) →
`{puzzle, valid, solution, confidences, low_confidence, blank_count,
elapsed_ms}`. 422 when no grid is found, 400 undecodable/too small,
413 > 12 MB. `GET /api/health` → `{status, model_present}`.
`POST /api/solve-grid` (`{"puzzle": 9x9 ints}`) → same shape, re-solves a
user-edited grid (powers click-to-correct). 422 on malformed grids;
valid-but-contradictory grids return 200 with `valid: false`.

## Recognition accuracy (real measurements, `data/accuracy_pipeline.json`)

Held-out synthetic set — 12 freshly generated puzzles (seed 20260,
unseen fonts/jitter mix: rotation, perspective, noise, small sizes):

| metric | value |
|---|---|
| board detected | 12/12 |
| per-cell accuracy (all 81 cells) | **99.28 %** |
| given-digit accuracy | 98.38 % (425/432) |
| blank accuracy | 100 % |
| perfectly recognised puzzles | 10/12 (misses: 3 and 4 cells) |

Real images from Wikimedia Commons:

| image | source | result |
|---|---|---|
| `wiki_puzzle.png` (printed puzzle) | commons.wikimedia.org/wiki/File:Sudoku_Puzzle_by_L2G-20050714_standardized_layout.svg | detected, **100 %** per-cell (all 81 cells vs ground truth) |
| `handwritten.jpg` (clean scan, thin grey inner lines) | commons.wikimedia.org/wiki/File:9x9_sudoku_2022032301.jpg | detected, **100 %** per-cell |
| `newspaper.jpg` (tilted phone photo, ballpoint entries, heavy vignette, neighbouring grids in frame) | commons.wikimedia.org/wiki/File:Sudoku_en_peri%C3%B3dico.jpg | **NOT detected — `/api/solve` returns 422.** Out of scope (see below). |
| `tests/data/screenshot_dark.png` (dark-mode app screenshot: light lines on near-black, faint cell lines) | user-supplied | detected, **100 %** per-cell, solved |
| `tests/data/screenshot_light.png` (light app screenshot, highlighted cells, faint cell lines) | user-supplied | detected, **100 %** per-cell, solved |

Honest summary: printed/scan-quality images and app screenshots (light
or dark mode) are read essentially perfectly; a difficult angled
newspaper photo with handwriting and vignetting is rejected outright
rather than mis-solved. Scope is online images only (screenshots, web
images), so phone photos are not a target (decided 2026-11-28).

## Known limitations / phase 2

- Phone photos (tilted, vignetted, handwritten): out of scope; online
  images only.
- Click-to-correct is implemented (see "How it works" / API above).
- Serving behind Nginx Proxy Manager: handled by Brett outside this repo.
