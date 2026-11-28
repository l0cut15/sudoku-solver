"""OpenCV grid detection: find the Sudoku board in a photo, warp it square,
and extract 81 cell crops with per-cell ink statistics.

Pure OpenCV/numpy — no torch, no EasyOCR.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

OUT_SIZE = 450          # warped board is 450x450 (50px per cell)
CELL = OUT_SIZE // 9
INNER = 34              # central crop of each cell used for the digit
NORM = 28               # final normalised digit image size


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).flatten()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _has_grid_lines(gray: np.ndarray, quad: np.ndarray,
                    min_score: float = 0.65) -> bool:
    """Warp candidate quad and require real grid-line structure inside.

    Two views of the warped board must agree:
    * global Otsu (catches the thick box lines; noise can also look dense
      under closing, so this is only a weak floor);
    * adaptive mean threshold (real grids score ~0.85-1.0 along line
      positions because their lines are locally darker than their
      neighbourhood; random noise collapses to ~0.34).
    Light blur only: medianBlur erases thin printed lines, the signal here.

    App screenshots often draw the thin cell lines so faintly (light grey on
    white, dark grey on near-black) that they vanish at 450px, while the
    thick 3x3 box lines stay crisp. So a board also passes when both
    interior box lines (1/3 and 2/3) are strong on both axes; noise cannot
    put near-full-length lines at exactly those positions.
    """
    warped = warp_board(gray, quad)
    blur = cv2.GaussianBlur(warped, (3, 3), 0)
    _, th = cv2.threshold(blur, 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if _line_score(th) < 0.25:
        return False
    ad = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 45, 15)
    if _line_score(ad) >= min_score:
        return True
    return _line_score(ad, lines=(3, 6), reduce=min) >= 0.8


def find_grid_quad(img: np.ndarray,
                   min_line_score: float = 0.65) -> np.ndarray | None:
    """Locate the puzzle outline; returns 4 ordered corners (tl,tr,br,bl)
    in original-image coords, or None if nothing plausible is found."""
    gray = _to_gray(img)
    h, w = gray.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)
    # Dark-mode screenshots draw light lines on a dark board; everything
    # below assumes dark ink on a light page, so try the likelier polarity
    # first and fall back to the other.
    inv = cv2.bitwise_not(gray)
    for g in ((inv, gray) if gray.mean() < 128 else (gray, inv)):
        quad = _find_quad_one_polarity(g, min_line_score)
        if quad is not None:
            return quad / scale
    return None


def _find_quad_one_polarity(gray: np.ndarray,
                            min_line_score: float) -> np.ndarray | None:
    """find_grid_quad body for one polarity (dark ink on light), in the
    (possibly downscaled) coords of `gray`."""
    img_area = gray.shape[0] * gray.shape[1]

    denoised = cv2.medianBlur(gray, 3)
    blur = cv2.GaussianBlur(denoised, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 41, 10)
    # Reference ink mask for boundary scoring (Otsu: immune to light noise).
    ink_ref = cv2.dilate(otsu, np.ones((7, 7), np.uint8))

    candidates: list[tuple[float, np.ndarray]] = []
    for th in (otsu, adaptive):
        dil = cv2.dilate(th, np.ones((5, 5), np.uint8), iterations=1)
        contours, _ = cv2.findContours(dil, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.30 * img_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = order_points(approx.reshape(4, 2))
                if _plausible_rect(quad):
                    candidates.append((area, quad))

    # A real board outline carries a dark line along its edge; noise blobs
    # do not. Prefer boundary coverage, then area.
    passed = []
    for area, quad in candidates:
        cov = _boundary_coverage(ink_ref, quad)
        if cov >= 0.55:
            passed.append((round(cov, 2), area, quad))
    passed.sort(key=lambda t: (t[0], t[1]), reverse=True)

    # Final gate: the warped interior must actually show 10x10 grid lines
    # (noise images yield rectangle-ish contours with no line structure).
    for _, _, quad in passed:
        if _has_grid_lines(gray, quad, min_line_score):
            return quad

    # Fallback: rotated bounding box of Otsu foreground pixels.
    ys, xs = np.where(cv2.dilate(otsu, np.ones((5, 5), np.uint8)) > 0)
    if len(xs) >= 200:
        box = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        quad = order_points(cv2.boxPoints(box))
        if (_plausible_rect(quad) and _boundary_coverage(ink_ref, quad) >= 0.5
                and _has_grid_lines(gray, quad, min_line_score)):
            return quad
    return None


def _boundary_coverage(ink_dilated: np.ndarray, quad: np.ndarray,
                       n_samples: int = 60) -> float:
    """Fraction of boundary sample points with ink nearby."""
    hit = tot = 0
    h, w = ink_dilated.shape[:2]
    for i in range(4):
        p0, p1 = quad[i], quad[(i + 1) % 4]
        for t in np.linspace(0.05, 0.95, n_samples):
            x = int(round(p0[0] + t * (p1[0] - p0[0])))
            y = int(round(p0[1] + t * (p1[1] - p0[1])))
            if 0 <= y < h and 0 <= x < w:
                tot += 1
                hit += ink_dilated[y, x] > 0
    return hit / max(tot, 1)


def _plausible_rect(quad: np.ndarray) -> bool:
    """Reject degenerate quads: min angle > 45 deg, opposite-edge ratio sane."""
    for i in range(4):
        p0, p1, p2 = quad[i - 1], quad[i], quad[(i + 1) % 4]
        v1, v2 = p0 - p1, p2 - p1
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if np.degrees(np.arccos(np.clip(cosang, -1, 1))) < 45:
            return False
    e = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
    if min(e) < 60:
        return False
    if e[0] / (e[2] + 1e-9) < 0.5 or e[1] / (e[3] + 1e-9) < 0.5:
        return False
    return True


def _line_score(board_bin: np.ndarray, lines=range(10),
                reduce=None) -> float:
    """Ink coverage along the given row/col grid-line positions (0..9) of a
    warped square board, averaged by default (or combined with `reduce`).
    Printed grids score >0.9; random noise has no line structure and stays
    near 0.55."""
    scores = []
    n = board_bin.shape[0]
    for i in lines:
        p = min(round(i * (n - 1) / 9), n - 1)
        band = slice(max(0, p - 3), min(n, p + 4))
        scores.append(float((board_bin[band, :] > 0).mean(axis=1).max()))
        scores.append(float((board_bin[:, band] > 0).mean(axis=0).max()))
    if reduce is not None:
        return float(reduce(scores))
    return sum(scores) / len(scores)


def warp_board(img: np.ndarray, quad: np.ndarray,
               out_size: int = OUT_SIZE) -> np.ndarray:
    """Perspective-warp the quad to an out_size square (grayscale)."""
    dst = np.array([[0, 0], [out_size - 1, 0], [out_size - 1, out_size - 1],
                    [0, out_size - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    gray = _to_gray(img)
    return cv2.warpPerspective(gray, M, (out_size, out_size),
                               flags=cv2.INTER_LINEAR, borderValue=255)


@dataclass
class Cell:
    row: int
    col: int
    gray: np.ndarray            # INNER x INNER raw crop (light bg)
    digit: np.ndarray | None    # NORM x NORM float32 0..1, ink=high; None if blank
    ink: int                    # ink-pixel count after cleanup
    blank: bool


def board_binary(board: np.ndarray) -> np.ndarray:
    """Board-level Otsu ink mask (light background assumed): ink -> 255.

    A single global threshold is far more robust than per-cell Otsu, which
    invents structure on blank, slightly textured cells.
    """
    light = board if board.mean() >= 128 else cv2.bitwise_not(board)
    blur = cv2.GaussianBlur(cv2.medianBlur(light, 3), (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def digit_from_binary(bw_cell: np.ndarray) -> tuple[np.ndarray | None, int]:
    """From an INNERxINNER binary cell (ink=255), produce a NORM x NORM
    float digit (white ink on black), or (None, ink_count) if blank.
    """
    # Remove tiny speckles (sensor noise remnants).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw_cell, connectivity=8)
    keep = np.zeros_like(bw_cell)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 12:
            keep[labels == i] = 255
    ink = int(np.count_nonzero(keep))
    if ink < 25:
        return None, ink
    # Largest component = the digit (drops stray grid-line fragments).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(keep, connectivity=8)
    if n <= 1:
        return None, ink
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main = (labels == biggest).astype(np.uint8) * 255
    if int(np.count_nonzero(main)) < 25:
        return None, ink
    ys, xs = np.where(main > 0)
    digit = main[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = digit.shape
    # Resize to NORM x NORM keeping aspect ratio, centred.
    target = NORM - 6
    scale = target / max(h, w)
    nh, nw = max(4, int(round(h * scale))), max(4, int(round(w * scale)))
    resized = cv2.resize(digit, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((NORM, NORM), np.uint8)
    oy, ox = (NORM - nh) // 2, (NORM - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas.astype(np.float32) / 255.0, ink


def extract_cells(warped: np.ndarray) -> list[Cell]:
    """Split a warped board into 81 Cell objects (row-major)."""
    light = warped if warped.mean() >= 128 else cv2.bitwise_not(warped)
    binary = board_binary(warped)
    cells: list[Cell] = []
    pad = (CELL - INNER) // 2
    for r in range(9):
        for c in range(9):
            y = r * CELL + pad
            x = c * CELL + pad
            crop = light[y:y + INNER, x:x + INNER]
            bw_crop = binary[y:y + INNER, x:x + INNER]
            digit, ink = digit_from_binary(bw_crop)
            cells.append(Cell(row=r, col=c, gray=crop, digit=digit,
                              ink=ink, blank=digit is None))
    return cells


@dataclass
class Board:
    quad: np.ndarray            # corners in original image coords
    warped: np.ndarray          # 450x450 grayscale
    cells: list[Cell] = field(default_factory=list)

    @property
    def blank_grid(self) -> list[list[int]]:
        """1 per cell where a digit was found, 0 where blank."""
        return [[0 if self.cells[r * 9 + c].blank else 1
                 for c in range(9)] for r in range(9)]


def detect_board(img: np.ndarray) -> Board | None:
    """Full P2 pipeline: image -> quad -> warp -> 81 cells."""
    quad = find_grid_quad(img)
    if quad is None:
        return None
    warped = warp_board(img, quad)
    return Board(quad=quad, warped=warped, cells=extract_cells(warped))
