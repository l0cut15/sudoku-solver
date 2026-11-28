"""Synthetic Sudoku puzzle image generation (P2/P3 test + training data).

Generates random valid puzzles and renders them as images with PIL using
several system TTF/OTF fonts, with optional rotation, noise and a simulated
camera perspective warp.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Print-style fonts like newspaper puzzles (verified present on rpi5).
FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
]

CANVAS = 540  # puzzle image size, 60px per cell


def _unit_cells():
    units = []
    for i in range(9):
        units.append([(i, c) for c in range(9)])
        units.append([(r, i) for r in range(9)])
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            units.append([(br + dr, bc + dc) for dr in range(3) for dc in range(3)])
    return units


def random_solution(rng: random.Random) -> list[list[int]]:
    """Random complete valid grid via shuffled backtracking."""
    grid = [[0] * 9 for _ in range(9)]
    digits = list(range(1, 10))

    def ok(r, c, d):
        for i in range(9):
            if grid[r][i] == d or grid[i][c] == d:
                return False
        br, bc = 3 * (r // 3), 3 * (c // 3)
        return all(grid[br + dr][bc + dc] != d for dr in range(3) for dc in range(3))

    def fill(pos):
        if pos == 81:
            return True
        r, c = divmod(pos, 9)
        order = digits[:]
        rng.shuffle(order)
        for d in order:
            if ok(r, c, d):
                grid[r][c] = d
                if fill(pos + 1):
                    return True
                grid[r][c] = 0
        return False

    assert fill(0)
    return grid


def make_puzzle(solution: list[list[int]], rng: random.Random,
                remove: int = 45) -> list[list[int]]:
    """Dig holes in a solution grid (keeps 81-remove givens)."""
    puzzle = [row[:] for row in solution]
    cells = [(r, c) for r in range(9) for c in range(9)]
    rng.shuffle(cells)
    for r, c in cells[:remove]:
        puzzle[r][c] = 0
    return puzzle


def render_puzzle(grid: list[list[int]], rng: random.Random | None = None,
                  size: int = CANVAS, fonts: list[str] | None = None,
                  rotate_deg: float = 0.0, noise: float = 0.0,
                  persp: float = 0.0, font_size: int | None = None,
                  margin: int | None = None) -> np.ndarray:
    """Render a grid to a BGR uint8 image.

    rotate_deg: in-plane rotation; noise: additive gaussian sigma (0-255);
    persp: max px of corner displacement for a simulated camera tilt.
    margin: white background border around the board (real photos have one).
    """
    rng = rng or random.Random(0)
    fonts = fonts or FONTS
    if margin is None:
        margin = size // 10
    cell = size // 9
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)

    if font_size is None:
        font_size = int(cell * 0.72)
    # One font per puzzle (newspaper-like), occasionally mixed per cell.
    puzzle_font_path = rng.choice(fonts)
    mixed = rng.random() < 0.25
    fonts_cache = {}

    def get_font(path):
        if path not in fonts_cache:
            fonts_cache[path] = ImageFont.truetype(path, font_size)
        return fonts_cache[path]

    # digits first (under the lines, like printed puzzles)
    for r in range(9):
        for c in range(9):
            v = grid[r][c]
            if not v:
                continue
            path = rng.choice(fonts) if mixed else puzzle_font_path
            f = get_font(path)
            text = str(v)
            bb = draw.textbbox((0, 0), text, font=f)
            w, h = bb[2] - bb[0], bb[3] - bb[1]
            x = c * cell + (cell - w) / 2 - bb[0]
            y = r * cell + (cell - h) / 2 - bb[1]
            jitter_x = rng.uniform(-2, 2)
            jitter_y = rng.uniform(-2, 2)
            draw.text((x + jitter_x, y + jitter_y), text, fill=20, font=f)

    # grid lines
    thin, thick = 1, max(2, size // 180)
    for i in range(10):
        w = thick if i % 3 == 0 else thin
        p = min(i * cell, size - w)
        draw.rectangle([p, 0, p + w - 1, size - 1], fill=0)
        draw.rectangle([0, p, size - 1, p + w - 1], fill=0)

    arr = np.asarray(img, dtype=np.float64)
    if margin > 0:
        arr = np.pad(arr, margin, constant_values=255.0)
    if noise:
        arr = np.clip(arr + rng_gauss(arr.shape, noise, rng), 0, 255)

    out = cv2_convert(np.uint8(arr), rotate_deg, persp, rng)
    return out


def rng_gauss(shape, sigma, rng):
    nprng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    return nprng.normal(0.0, sigma, size=shape)


def cv2_convert(gray: np.ndarray, rotate_deg: float, persp: float,
                rng: random.Random) -> np.ndarray:
    """Apply rotation + optional perspective tilt; return BGR uint8."""
    import cv2
    h, w = gray.shape
    if rotate_deg:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rotate_deg, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        gray = cv2.warpAffine(gray, M, (nw, nh), borderValue=255)
    if persp:
        h, w = gray.shape
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = src + np.float32([[rng.uniform(-persp, persp), rng.uniform(-persp, persp)]
                                for _ in range(4)])
        M = cv2.getPerspectiveTransform(src, dst)
        gray = cv2.warpPerspective(gray, M, (w, h), borderValue=255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
