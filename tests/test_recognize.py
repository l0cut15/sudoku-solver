"""Recognition + API tests: ONNX parity, end-to-end on synthetic puzzles,
and the /api/solve contract via TestClient."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.grid import detect_board
from app.main import app
from app.recognize import DEFAULT_MODEL, recognize
from train import cnn_numpy as cn
from train.puzzle_gen import make_puzzle, random_solution, render_puzzle

pytestmark = pytest.mark.skipif(
    not DEFAULT_MODEL.exists(), reason="run train.train_digits first")

client = TestClient(app)


def _png(img_bgr):
    import cv2
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def test_onnx_matches_numpy_forward():
    p = cn.init_params(np.random.default_rng(0))
    x = np.random.default_rng(1).random((4, 28, 28, 1)).astype(np.float32)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(DEFAULT_MODEL),
                                providers=["CPUExecutionProvider"])
    # same weights as numpy? No — compare graph vs numpy using SAME params
    # by exporting the random params to a temp file.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = f"{td}/m.onnx"
        cn.export_to_onnx(p, path)
        s2 = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        got = s2.run(["probs"], {"input": x})[0]
    ref = cn.predict(p, x)
    assert np.abs(got - ref).max() < 1e-4


def test_recognize_clean_synthetic_puzzles():
    import random
    rng = random.Random(555)
    wrong_total = 0
    for puzzle_i in range(3):
        sol = random_solution(rng)
        puzzle = make_puzzle(sol, rng, remove=45)
        img = render_puzzle(puzzle, rng, size=560)   # BGR uint8
        board = detect_board(img)
        assert board is not None, "board not found"
        values, conf = recognize(board)
        for r in range(9):
            for c in range(9):
                if puzzle[r][c] != values[r][c]:
                    wrong_total += 1
    assert wrong_total == 0, f"{wrong_total} misread cells on clean renders"


def test_api_solve_roundtrip():
    import random
    rng = random.Random(321)
    sol = random_solution(rng)
    puzzle = make_puzzle(sol, rng, remove=45)
    img = render_puzzle(puzzle, rng, size=560)
    r = client.post("/api/solve",
                    files={"file": ("p.png", _png(img), "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["puzzle"] == puzzle
    assert d["valid"] is True
    assert d["solution"] is not None
    # solution extends givens and is a valid completed grid
    for row_p, row_s in zip(d["puzzle"], d["solution"]):
        for p, s in zip(row_p, row_s):
            assert p == 0 or p == s
    from app.solver import is_solved
    assert is_solved(d["solution"])
    assert len(d["confidences"]) == 9 and len(d["confidences"][0]) == 9
    assert 0 <= len(d["low_confidence"]) <= 81


def test_api_rejects_noise():
    noise = np.random.default_rng(9).integers(
        0, 255, (200, 200, 3), dtype=np.uint8)
    r = client.post("/api/solve",
                    files={"file": ("n.png", _png(noise), "image/png")})
    assert r.status_code in (400, 422)


def test_api_rejects_non_image():
    r = client.post("/api/solve",
                    files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def _bgr(gray):
    import cv2
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
