"""Recognition accuracy measurement (honest numbers for KANBAN/README).

Run from repo root:  .venv/bin/python -m train.eval_accuracy
Writes data/accuracy_pipeline.json and prints a summary.

Metrics per image set:
* board detection rate;
* per-cell accuracy over all 81 cells (a cell counts only if blank/given
  state AND digit match);
* given-digit accuracy (cells whose ground truth is a digit);
* blank accuracy.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

from app.grid import detect_board
from app.recognize import recognize
from train.puzzle_gen import make_puzzle, random_solution, render_puzzle

REPO = Path(__file__).resolve().parent.parent

# Ground truth for the real images.
WIKI_GT = ("53..7....6..195....98....6.8...6...3"
           "4..8.3..1"
           "7...2...6.6....28....419..5....8..79")
HANDWRITTEN_GT = ("96_81____"
                  "7____2___"
                  "__8_76_12"
                  "671_2__38"
                  "_3_68__97"
                  "___73__61"
                  "54_36___9"
                  "18_29__54"
                  "_96_4__7_")


def _gt_to_grid(s: str) -> list[list[int]]:
    s = s.replace("_", "0").replace(".", "0")
    assert len(s) == 81, len(s)
    return [[int(v) for v in s[r * 9:(r + 1) * 9]] for r in range(9)]


def score_cells(gt, values) -> dict:
    tot = given_ok = blank_ok = given_tot = blank_tot = 0
    for r in range(9):
        for c in range(9):
            tot += 1
            if gt[r][c]:
                given_tot += 1
                given_ok += gt[r][c] == values[r][c]
            else:
                blank_tot += 1
                blank_ok += values[r][c] == 0
    return {"cells": tot, "cell_acc": given_ok + blank_ok,
            "given": given_tot, "given_ok": given_ok,
            "blank": blank_tot, "blank_ok": blank_ok}


def synth_set(n=12, seed=20260):
    rng = random.Random(seed)
    variants = [{}, {"rotate_deg": 2.5}, {"rotate_deg": -3.0},
                {"persp": 18}, {"rotate_deg": 2.0, "persp": 15, "noise": 9.0},
                {"size": 400, "noise": 6.0}]
    out = []
    for i in range(n):
        sol = random_solution(rng)
        puz = make_puzzle(sol, rng, remove=45)
        v = variants[i % len(variants)]
        img = render_puzzle(puz, rng, **({"size": 560} | v))
        out.append((f"synth{i}", img, puz))
    return out


def run_one(img) -> tuple[bool, list[list[int]] | None, list[list[float]] | None]:
    board = detect_board(img)
    if board is None:
        return False, None, None
    values, conf = recognize(board)
    return True, values, conf


def main():
    report = {}
    agg = {"det": 0, "n": 0, **{k: 0 for k in
                                ("cells", "cell_acc", "given", "given_ok",
                                 "blank", "blank_ok")}}
    per_image = []
    for name, img, gt in synth_set():
        agg["n"] += 1
        det, values, _ = run_one(img)
        det_ok = det and gt == values
        agg["det"] += int(det)
        if det:
            s = score_cells(gt, values)
            for k, v in s.items():
                agg[k] += v
            per_image.append((name, s["cell_acc"], s["cell_acc"] == 81))
        else:
            per_image.append((name, None, False))
    cells = max(agg["cells"], 1)
    report["synthetic"] = {
        "images": agg["n"],
        "board_detected": agg["det"],
        "per_cell_accuracy_pct": round(100 * agg["cell_acc"] / cells, 2),
        "given_digit_accuracy_pct": round(100 * agg["given_ok"]
                                          / max(agg["given"], 1), 2),
        "blank_accuracy_pct": round(100 * agg["blank_ok"]
                                    / max(agg["blank"], 1), 2),
        "perfect_puzzles": int(sum(p for *_, p in per_image)),
        "per_image": [(n, a) for n, a, _ in per_image],
    }

    real = []
    for path, gt_str, note in [
            ("data/real/wiki_puzzle.png", WIKI_GT,
             "Wikipedia L2G-20050714 puzzle, printed SVG rendered at 1200px "
             "(https://commons.wikimedia.org/wiki/"
             "File:Sudoku_Puzzle_by_L2G-20050714_standardized_layout.svg)"),
            ("data/real/handwritten.jpg", HANDWRITTEN_GT,
             "Commons 9x9 sudoku 2022032301, clean scan, thin grey inner "
             "lines (https://commons.wikimedia.org/wiki/"
             "File:9x9_sudoku_2022032301.jpg)"),
            ("data/real/newspaper.jpg", None,
             "Commons Sudoku en periodico, tilted cropped photo with blue "
             "pen handwriting, heavy vignette (https://commons.wikimedia."
             "org/wiki/File:Sudoku_en_peri%C3%B3dico.jpg)")]:
        p = REPO / path
        if not p.exists():
            real.append({"file": path, "error": "missing"})
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        det, values, conf = run_one(img)
        entry = {"file": path, "detected": det, "note": note}
        if det and values is not None:
            if gt_str is not None:
                s = score_cells(_gt_to_grid(gt_str), values)
                entry.update({"per_cell_accuracy_pct":
                              round(100 * s["cell_acc"] / s["cells"], 2),
                              "given_accuracy_pct":
                              round(100 * s["given_ok"] / max(s["given"], 1), 2),
                              "blank_accuracy_pct":
                              round(100 * s["blank_ok"] / max(s["blank"], 1), 2)})
            entry["recognised"] = [["".join(map(str, r)) for r in values]]
        real.append(entry)
    report["real"] = real

    out = REPO / "data" / "accuracy_pipeline.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["synthetic"], indent=2))
    for e in report["real"]:
        print(e.get("file"), "detected:", e.get("detected"),
              "cell%:", e.get("per_cell_accuracy_pct"))


if __name__ == "__main__":
    main()
