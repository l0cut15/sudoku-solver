# Sudoku Solver

Upload a screenshot of a Sudoku puzzle. The server finds the grid, reads the
digits with a small CNN, solves the puzzle, and shows the solution next to
the recognised grid. Click any cell to correct a misread digit and it
re-solves straight away. You can download the result as a `.txt` file.

Everything runs locally on the server (a Raspberry Pi 5 on the LAN), with no
cloud calls. The serving process is torch-free, using OpenCV and onnxruntime.

- **Input:** screenshots and web images, in light or dark mode. Phone photos
  of printed puzzles are out of scope (see [Limitations](#limitations)).
- **Stack:** FastAPI + vanilla JS, Python 3.13, OpenCV, a NumPy-trained CNN
  served with ONNX Runtime, and a pure-stdlib backtracking solver.

## Install (Docker)

The image is published on Docker Hub as
[`l0cut15/sudoku-solver`](https://hub.docker.com/r/l0cut15/sudoku-solver)
for `linux/amd64` and `linux/arm64`. You only need this `compose.yaml` (the
same file is in the repo root):

```yaml
services:
  sudoku:
    image: l0cut15/sudoku-solver:latest
    container_name: sudoku-solver
    ports:
      - "${SUDOKU_PORT:-8321}:8321"
    restart: unless-stopped
    read_only: true
    tmpfs:
      - /tmp
```

```bash
mkdir sudoku-solver && cd sudoku-solver   # save compose.yaml here
docker compose up -d                      # → http://<host>:8321
```

```bash
echo SUDOKU_PORT=8124 > .env            # publish on a different host port
docker compose pull && docker compose up -d   # update to the latest image
docker compose logs -f                  # tail logs
docker compose down                     # stop
```

The image is `python:3.13-slim` plus the runtime dependencies only (~384 MB).
It runs as a non-root user on a read-only root filesystem and has a
`HEALTHCHECK` on `/api/health`. It contains `app/`, `static/` and
`data/model.onnx`; the training code, test data and dev dependencies are left
out (see `.dockerignore`).

### Build from source

```bash
docker compose -f compose.yaml -f compose.build.yaml up -d --build
```

### Publishing a new image

Build each architecture natively and combine them into one multi-arch tag.
Here `$SHA` is `git rev-parse --short HEAD`.

```bash
# on an arm64 host (rpi5)
docker build -t l0cut15/sudoku-solver:$SHA-arm64 . && docker push l0cut15/sudoku-solver:$SHA-arm64
# on an amd64 host (10.10.11.11, /containers/sudoku-solver)
docker build -t l0cut15/sudoku-solver:$SHA-amd64 . && docker push l0cut15/sudoku-solver:$SHA-amd64
# then, on either host
docker buildx imagetools create -t l0cut15/sudoku-solver:$SHA -t l0cut15/sudoku-solver:latest \
  l0cut15/sudoku-solver:$SHA-amd64 l0cut15/sudoku-solver:$SHA-arm64
```

`:legacy-2025-08` is the earlier (Aug 2025) app that used to be `:latest`
(port 8000); it's kept only as a backup.

## Local development

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt     # runtime + train + test deps
.venv/bin/python -m pytest                          # 32 tests, ~3 s
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8321
```

`requirements.txt` contains the runtime dependencies (what the Docker image
installs). `requirements-dev.txt` adds Pillow and onnx for training, and
pytest and httpx for tests. All versions are pinned.

uvicorn runs without `--reload`, so restart it after code changes. If a
restart seems to have no effect, check `ss -ltnp | grep 8321` for a stale
instance still holding the port.

### Retraining the digit model (optional)

```bash
.venv/bin/python -m train.dataset        # render synthetic multi-font digit set
.venv/bin/python -m train.train_digits   # train CNN (~1 min) → data/model.onnx
.venv/bin/python -m train.eval_accuracy  # pipeline accuracy → data/accuracy_pipeline.json
```

`data/model.onnx`, `data/accuracy.json` and `data/accuracy_pipeline.json` are
generated artifacts. Regenerate them with these scripts rather than editing
them by hand.

## How it works

```
image ─► grid.py ─────────────► recognize.py ────────────► solver.py ──► JSON
         find grid, warp to      CNN (ONNX) + template        bitmask MRV
         450×450, 81 cell        cross-check → digit +        backtracking,
         crops, blank detection  per-cell confidence          search budget
```

| Stage | Module | Details |
|---|---|---|
| Grid | `app/grid.py` | OpenCV contours → plausible quads ranked by boundary-ink coverage → perspective warp to 450×450. Both polarities are tried (dark-mode screenshots). A candidate must show real grid-line structure, which rejects non-puzzle uploads. Faint thin cell lines are accepted when the thick 3×3 box lines are strong. |
| Cells | `app/grid.py` | 81 crops, global Otsu binarisation, connected-component blank detection. |
| Digits | `app/recognize.py` | Tiny CNN (conv8→conv16→fc48→9, ~60k params), written from scratch in NumPy (`train/cnn_numpy.py`, gradient-checked), trained on synthetic digits, exported to ONNX. A template-matching cross-check within each puzzle is blended into a per-cell confidence, and cells below 0.75 are flagged. |
| Solver | `app/solver.py` | Backtracking with most-constrained-cell ordering over bitmask candidates. A 200k-placement budget (about 0.7 s on the Pi) stops adversarial grids from hanging the server. |
| API | `app/main.py` | FastAPI. It also serves `static/`. |
| UI | `static/index.html` | Single file with no build step. Upload by drag & drop, browse or paste; side-by-side puzzle and solution; digit pad for corrections; light and dark themes; `.txt` export. |

## API

| Endpoint | Request | Response |
|---|---|---|
| `POST /api/solve` | multipart `file` (image ≤ 12 MB) | solve result (below) |
| `POST /api/solve-grid` | `{"puzzle": [[int×9]×9]}`, 0 = blank | solve result; used by click-to-correct |
| `GET /api/health` | — | `{"status": "ok", "model_present": true}` |

Solve result:

```json
{
  "puzzle": [[...]], "solution": [[...]] | null,
  "valid": true, "timed_out": false,
  "confidences": [[...]], "low_confidence": [[r, c], ...],
  "blank_count": 43, "elapsed_ms": 130
}
```

- `valid: false` means duplicate digits in a row, column or box.
- `solution: null` with `valid: true` means the grid has no solution, or
  `timed_out: true` if the search budget ran out. Either way, a digit was
  almost certainly misread.
- Errors: `400` undecodable or too small, `413` over 12 MB, `422` no Sudoku
  grid found (or a malformed `/api/solve-grid` body).

## Recognition accuracy

These are measured results from `data/accuracy_pipeline.json` and the tests.

**Held-out synthetic set** (12 freshly generated puzzles, unseen font and
jitter mix: rotation, perspective, noise, small sizes):

| Metric | Value |
|---|---|
| Board detected | 12/12 |
| Per-cell accuracy (all 81 cells) | **99.28 %** |
| Given-digit accuracy | 98.38 % (425/432) |
| Blank accuracy | 100 % |
| Perfectly recognised puzzles | 10/12 (misses: 3 and 4 cells) |

**Real images:**

| Image | Result |
|---|---|
| `tests/data/screenshot_light.png`, light app screenshot with highlighted cells and faint cell lines | 100 % per-cell, solved |
| `tests/data/screenshot_dark.png`, dark-mode app screenshot | 100 % per-cell, solved |
| `data/real/wiki_puzzle.png`, printed puzzle ([source](https://commons.wikimedia.org/wiki/File:Sudoku_Puzzle_by_L2G-20050714_standardized_layout.svg)) | 100 % per-cell, solved |
| `data/real/handwritten.jpg`, clean scan with thin grey lines ([source](https://commons.wikimedia.org/wiki/File:9x9_sudoku_2022032301.jpg)) | 100 % per-cell, solved |
| `data/real/newspaper.jpg`, tilted phone photo with vignette and neighbouring grids ([source](https://commons.wikimedia.org/wiki/File:Sudoku_en_peri%C3%B3dico.jpg)) | **Not detected (422).** Out of scope. |

## Limitations

- **Phone photos** (tilted, vignetted, handwritten) are usually rejected with
  "no Sudoku grid found". This is by design, since scope is online images only.
- **Multiple solutions:** if a misread leaves an under-constrained grid, one
  valid solution is shown without warning that others exist.
- **Deviation from `spec.md`:** the spec mentions EasyOCR. It was replaced
  with an ONNX CNN plus template matching to keep the Pi runtime small and
  torch-free (see `PLAN.md`).
- Reverse proxying (Nginx Proxy Manager) is handled outside this repo.

## Project layout

```
app/            FastAPI app + pipeline stages (grid → recognize → solver)
static/         single-page frontend (index.html)
train/          synthetic data, NumPy CNN, ONNX export, accuracy eval
data/           model.onnx (served), accuracy reports, real sample images
tests/          pytest suite (one file per module + smoke/screenshot/API guards)
Dockerfile, .dockerignore
compose.yaml    install from Docker Hub · compose.build.yaml  build-from-source override
spec.md         original brief · PLAN.md  design decisions · KANBAN.md  progress
```
