"""P2 tests: grid detection, perspective warp, 81-cell extraction,
and blank-cell detection on synthetic augmented puzzle images."""
import random

import numpy as np
import pytest

from app.grid import detect_board
from train.puzzle_gen import make_puzzle, random_solution, render_puzzle

VARIANTS = [
    dict(),                                        # clean render
    dict(rotate_deg=3.0),                          # slight tilt
    dict(rotate_deg=-4.5),
    dict(persp=25),                                # camera perspective
    dict(rotate_deg=2.0, persp=20, noise=8.0),     # combo
    dict(size=380),                                # smaller image
    dict(size=720, noise=12.0),
]


@pytest.fixture(scope="module")
def puzzles():
    rng = random.Random(1234)
    sols = [random_solution(rng) for _ in range(3)]
    return [make_puzzle(s, rng, remove=rng.choice([40, 48, 52])) for s in sols]


def blank_map(puzzle):
    return [[0 if puzzle[r][c] == 0 else 1 for c in range(9)] for r in range(9)]


def test_grid_detection_and_blank_detection_across_variants(puzzles):
    rng = random.Random(99)
    checks = 0
    for puzzle in puzzles:
        for v in VARIANTS:
            img = render_puzzle(puzzle, rng=rng, **v)
            board = detect_board(img)
            assert board is not None, f"quad not found for variant {v}"
            got = board.blank_grid
            want = blank_map(puzzle)
            wrong = [(r, c) for r in range(9) for c in range(9)
                     if got[r][c] != want[r][c]]
            # tolerance: at most 1 blank/given mix-up per image on hard variants
            assert len(wrong) <= 1, f"variant {v}: {len(wrong)} wrong cells {wrong}"
            checks += 1
    assert checks == len(puzzles) * len(VARIANTS)


def test_quad_found_on_rotated_image(puzzles):
    img = render_puzzle(puzzles[0], rng=random.Random(7), rotate_deg=6.5)
    board = detect_board(img)
    assert board is not None
    quad = board.quad
    # quad must be convex-ish and enclose most ink
    area = cv_area(quad)
    h, w = img.shape[:2]
    assert 0.4 * w * h < area < 1.3 * w * h


def cv_area(quad):
    import cv2
    return cv2.contourArea(quad.reshape(-1, 1, 2).astype(np.float32))


def test_no_board_returns_none():
    blank = np.full((300, 300, 3), 255, np.uint8)
    assert detect_board(blank) is None


def test_extract_cells_counts(puzzles):
    img = render_puzzle(puzzles[0], rng=random.Random(3))
    board = detect_board(img)
    assert board is not None
    assert len(board.cells) == 81
    assert {c.row for c in board.cells} == set(range(9))
    # givens produce normalised 28x28 digit images
    given = next(c for c in board.cells if not c.blank)
    assert given.digit.shape == (28, 28)
    assert 0.0 <= given.digit.min() and given.digit.max() <= 1.0
    assert given.digit.sum() > 10  # actually contains ink
