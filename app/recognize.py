"""Digit recognition: ONNX CNN classifier + template-match cross-check.

Produces per-cell value and confidence. Runtime deps: onnxruntime + cv2
only (no torch — enforced by tests/test_smoke.py).
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from app.grid import Board

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO / "data" / "model.onnx"
LOW_CONF = 0.75          # below this a cell is flagged in the UI
CLASS_TO_DIGIT = {i: i + 1 for i in range(9)}   # class 0..8 -> digits 1..9

_lock = threading.Lock()
_session = None
_session_path: str | None = None


def _get_session(model_path: str):
    """Lazy singleton ONNX session (uvicorn may run requests in threads)."""
    global _session, _session_path
    with _lock:
        if _session is None or _session_path != model_path:
            import onnxruntime as ort
            _session = ort.InferenceSession(model_path,
                                            providers=["CPUExecutionProvider"])
            _session_path = model_path
    return _session


def cnn_probs(digit_imgs: list[np.ndarray], model_path: str | Path) -> np.ndarray:
    """Classify a list of 28x28 float arrays -> (n, 9) probs."""
    if not digit_imgs:
        return np.zeros((0, 9), np.float32)
    sess = _get_session(str(model_path))
    x = np.stack(digit_imgs)[..., None].astype(np.float32)
    return sess.run(["probs"], {"input": x})[0]


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation of two same-size float images."""
    av = a.ravel() - a.mean()
    bv = b.ravel() - b.mean()
    na, nb = np.linalg.norm(av), np.linalg.norm(bv)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(av @ bv / (na * nb))


def template_cross_check(given_idx: list[int], digit_imgs: list[np.ndarray],
                         cnn_labels: list[int]) -> tuple[list[int], list[float]]:
    """For each given cell, best NCC per digit class from OTHER given cells.

    Returns (best_class, best_score) per cell; -1/0.0 when no comparison
    partner exists for the CNN's class (then the CNN stands alone).
    """
    n = len(given_idx)
    best_cls, best_score = [], []
    for i in range(n):
        scores: dict[int, float] = {}
        for j in range(n):
            if i == j:
                continue
            s = _ncc(digit_imgs[i], digit_imgs[j])
            lbl = cnn_labels[j]
            if s > scores.get(lbl, -2.0):
                scores[lbl] = s
        if scores:
            c, s = max(scores.items(), key=lambda kv: kv[1])
            best_cls.append(c)
            best_score.append(max(0.0, s))
        else:
            best_cls.append(-1)
            best_score.append(0.0)
    return best_cls, best_score


def recognize(board: Board, model_path: str | Path = DEFAULT_MODEL
              ) -> tuple[list[list[int]], list[list[float]]]:
    """Board -> (values 9x9 with 0=blank, confidences 9x9 with 1.0=blank)."""
    cells = board.cells
    given = [i for i, c in enumerate(cells) if not c.blank]
    imgs = [cells[i].digit for i in given]
    probs = cnn_probs(imgs, model_path)
    labels = [int(p.argmax()) for p in probs]

    tcls, tscore = template_cross_check(given, imgs, labels)

    values = [[0] * 9 for _ in range(9)]
    conf = [[1.0] * 9 for _ in range(9)]
    for i, cell in enumerate(cells):
        if cell.blank:
            # Near-threshold ink is the classic blank/given error source.
            r, c = divmod(i, 9)
            conf[r][c] = 0.85 if cell.ink >= 10 else 1.0
    for k, i in enumerate(given):
        r, c = divmod(i, 9)
        cnn_conf = float(probs[k].max())
        tcls_k = tcls[k]
        if tcls_k >= 0 and tscore[k] >= 0.5:
            if tcls_k == labels[k]:
                # independent visual agreement: blend up
                c_conf = min(1.0, 0.6 * cnn_conf + 0.4 * tscore[k])
            elif tscore[k] >= 0.8:
                # strong template evidence against the CNN answer
                c_conf = cnn_conf * 0.5
            else:
                # weak/ambiguous partner (e.g. digit unique in this puzzle)
                c_conf = cnn_conf * 0.9
        else:
            c_conf = cnn_conf
        values[r][c] = CLASS_TO_DIGIT[labels[k]]
        conf[r][c] = round(min(c_conf, 1.0), 3)
    return values, conf
