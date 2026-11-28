"""Tiny digit CNN — pure NumPy (training runs offline; runtime uses ONNX).

Architecture (NHWC internally, NCHW at the ONNX boundary):
  input 28x28x1 -> conv 3x3 x8  -> relu -> maxpool 2 -> 14x14x8
              -> conv 3x3 x16 -> relu -> maxpool 2 -> 7x7x16
              -> flatten 784 -> fc 48 -> relu -> fc 10 -> softmax

Classes: 0..8 map to digits 1..9. No torch, no frameworks — only numpy.
"""
from __future__ import annotations

import numpy as np

DTYPE = np.float32


def sliding(x: np.ndarray, k: int) -> np.ndarray:
    """(N,H,W,C) -> (N,OH,OW,k,k,C) with patch dims BEFORE channels.
    numpy's sliding_window_view returns (N,OH,OW,C,k,k), so move C last."""
    v = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))
    return np.moveaxis(v, 3, 5)


def pad1(x: np.ndarray) -> np.ndarray:
    return np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))


def conv_forward(x, W, b):
    """x (N,H,W,C_in), W (k,k,C_in,F) -> (N,H,W,F) (same padding, stride 1)."""
    k = W.shape[0]
    xp = pad1(x)
    n, H, Wd, C = x.shape
    col = sliding(xp, k).reshape(n, H, Wd, k * k * C)
    out = col.reshape(-1, k * k * C) @ W.reshape(k * k * C, -1) + b
    return out.reshape(n, H, Wd, -1)


def conv_backward(dY, x, W):
    """dY (N,H,W,F). Returns dX (N,H,W,C), dW (k,k,C,F), db (F,)."""
    k = W.shape[0]
    C = W.shape[2]
    F = W.shape[3]
    n, H, Wd, _ = dY.shape
    xp = pad1(x)
    col = sliding(xp, k).reshape(-1, k * k * C)
    dYr = dY.reshape(-1, F)
    dW = (col.T @ dYr).reshape(k, k, C, F)
    db = dYr.sum(axis=0)
    dcol = (dYr @ W.reshape(k * k * C, F).T).reshape(n, H, Wd, k, k, C)
    dXp = np.zeros_like(xp)
    for i in range(k):
        for j in range(k):
            dXp[:, i:i + H, j:j + Wd, :] += dcol[:, :, :, i, j, :]
    dX = dXp[:, 1:1 + H, 1:1 + Wd, :]
    return dX, dW, db


def pool_forward(x, size=2):
    """(N,H,W,C) -> (N,H/2,W/2,C), returns (out, mask)."""
    n, H, Wd, C = x.shape
    v = x.reshape(n, H // size, size, Wd // size, size, C)
    out = v.max(axis=(2, 4))
    mask = (v == out[:, :, None, :, None, :])
    return out, mask


def pool_backward(dY, mask):
    n, h, w, C = dY.shape
    size = mask.shape[2]
    # masks overlap when equal values tie; normalise by tie count
    ties = mask.sum(axis=(2, 4), keepdims=True).clip(min=1)
    dv = (dY[:, :, None, :, None, :] / ties * mask).reshape(n, h * size, w * size, C)
    return dv


def relu(z):
    return np.maximum(z, 0.0)


def softmax(z, axis=1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def he_init(fan_in, n_out, rng):
    return (rng.standard_normal((fan_in, n_out)) * np.sqrt(2.0 / fan_in)).astype(DTYPE)


def default_arch():
    return dict(c1=8, c2=16, fc=48, n_cls=9)


def init_params(rng: np.random.Generator, arch=None):
    a = arch or default_arch()
    p = {}
    p["W1"] = (rng.standard_normal((3, 3, 1, a["c1"])) * np.sqrt(2.0 / 9)).astype(DTYPE)
    p["b1"] = np.zeros(a["c1"], DTYPE)
    p["W2"] = (rng.standard_normal((3, 3, a["c1"], a["c2"])) * np.sqrt(2.0 / (9 * a["c1"]))).astype(DTYPE)
    p["b2"] = np.zeros(a["c2"], DTYPE)
    p["W3"] = he_init(7 * 7 * a["c2"], a["fc"], rng)
    p["b3"] = np.zeros(a["fc"], DTYPE)
    p["W4"] = he_init(a["fc"], a["n_cls"], rng)
    p["b4"] = np.zeros(a["n_cls"], DTYPE)
    return p


def forward(p, x):
    """x (N,28,28,1) float. Returns probs (N,n_cls) and cache."""
    z1 = conv_forward(x, p["W1"], p["b1"])
    a1 = relu(z1)
    q1, m1 = pool_forward(a1)
    z2 = conv_forward(q1, p["W2"], p["b2"])
    a2 = relu(z2)
    q2, m2 = pool_forward(a2)
    f = q2.reshape(x.shape[0], -1)
    z3 = f @ p["W3"] + p["b3"]
    a3 = relu(z3)
    z4 = a3 @ p["W4"] + p["b4"]
    probs = softmax(z4)
    cache = dict(x=x, z1=z1, a1=a1, q1=q1, m1=m1, z2=z2, a2=a2, q2=q2, m2=m2,
                 f=f, z3=z3, a3=a3, z4=z4, probs=probs)
    return probs, cache


def predict(p, x):
    """x (N,28,28,1) -> probs (N,n_cls)."""
    return forward(p, x)[0]


def grads(p, x, y):
    """Mini-batch CE gradients. y = int labels."""
    n = x.shape[0]
    probs, c = forward(p, x)
    d = (c["probs"] - np.eye(probs.shape[1], dtype=DTYPE)[y]) / n
    g = {}
    g["W4"] = c["a3"].T @ d
    g["b4"] = d.sum(axis=0)
    da3 = d @ p["W4"].T
    dz3 = da3 * (c["z3"] > 0)
    g["W3"] = c["f"].T @ dz3
    g["b3"] = dz3.sum(axis=0)
    dq2 = (dz3 @ p["W3"].T).reshape(c["q2"].shape)
    da2 = pool_backward(dq2, c["m2"])
    dz2 = da2 * (c["z2"] > 0)
    dq1, g["W2"], g["b2"] = conv_backward(dz2, c["q1"], p["W2"])
    da1 = pool_backward(dq1, c["m1"])
    dz1 = da1 * (c["z1"] > 0)
    _, g["W1"], g["b1"] = conv_backward(dz1, c["x"], p["W1"])
    loss = -np.log(np.clip(c["probs"][np.arange(n), y], 1e-12, None)).mean()
    return loss, g


def adam_init(p):
    return {k: [np.zeros_like(v), np.zeros_like(v)] for k, v in p.items()}


def adam_step(p, g, m, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, t=1):
    for k in p:
        m[k][0] = b1 * m[k][0] + (1 - b1) * g[k]
        m[k][1] = b2 * m[k][1] + (1 - b2) * g[k] ** 2
        mh = m[k][0] / (1 - b1 ** t)
        vh = m[k][1] / (1 - b2 ** t)
        p[k] -= lr * mh / (np.sqrt(vh) + eps)


def augment(x, rng: np.random.Generator):
    """Random affine + noise on a batch of 28x28x1 digits (in place copy)."""
    import cv2
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        img = x[i, :, :, 0]
        ang = np.deg2rad(rng.uniform(-12, 12))
        sc = rng.uniform(0.85, 1.15)
        sh = rng.uniform(-2, 2)
        sv = rng.uniform(-2, 2)
        M = np.array([[sc * np.cos(ang), sc * np.sin(ang), sh],
                      [-sc * np.sin(ang), sc * np.cos(ang), sv]], np.float32)
        w = cv2.warpAffine(img, M, (28, 28), borderValue=0.0)
        if rng.random() < 0.3:
            w = cv2.GaussianBlur(w, (3, 3), 0)
        if rng.random() < 0.4:
            w = np.clip(w + rng.normal(0, 0.06, (28, 28)), 0, 1)
        out[i, :, :, 0] = w
    return out


def export_to_onnx(p: dict, path: str) -> str:
    """Export params (from init_params/forward) to ONNX: input NHWC
    'input' (N,28,28,1) float32 -> 'probs' (N,n_cls). Graph permutes to
    NCHW internally. opset 17, dynamic batch."""
    from onnx import TensorProto, helper, numpy_helper

    a = dict(c1=p["W1"].shape[3], c2=p["W2"].shape[3], fc=p["W3"].shape[1],
             n_cls=p["W4"].shape[1])
    inits, nodes = [], []

    def init(arr, name):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def add(ncls, inputs, name, **attrs):
        nodes.append(helper.make_node(ncls, inputs, [name], name=name, **attrs))

    add("Transpose", ["input"], "xchw", perm=[0, 3, 1, 2])

    # conv blocks: NHWC weights (k,k,C,F) -> ONNX (F,C,k,k)
    for i in (1, 2):
        W = p[f"W{i}"].transpose(3, 2, 0, 1).astype(np.float32)
        init(W, f"W{i}")
        init(p[f"b{i}"].astype(np.float32), f"b{i}")
        src = "xchw" if i == 1 else f"a{i - 1}p"
        add("Conv", [src, f"W{i}", f"b{i}"], f"z{i}",
            kernel_shape=[3, 3], pads=[1, 1, 1, 1])
        add("Relu", [f"z{i}"], f"a{i}")
        add("MaxPool", [f"a{i}"], f"a{i}p", kernel_shape=[2, 2], strides=[2, 2])

    # numpy flatten is over NHWC; put channels back last before Flatten
    add("Transpose", ["a2p"], "a2p_hwc", perm=[0, 2, 3, 1])
    add("Flatten", ["a2p_hwc"], "flat", axis=1)
    # Gemm: y = A @ B^T + C  (numpy W (in,out) -> ONNX B (out,in) with transB=1)
    init(p["W3"].T.astype(np.float32), "W3t")
    init(p["b3"].astype(np.float32), "b3")
    add("Gemm", ["flat", "W3t", "b3"], "z3", transB=1)
    add("Relu", ["z3"], "a3")
    init(p["W4"].T.astype(np.float32), "W4t")
    init(p["b4"].astype(np.float32), "b4")
    add("Gemm", ["a3", "W4t", "b4"], "z4", transB=1)
    add("Softmax", ["z4"], "probs", axis=1)

    graph = helper.make_graph(
        nodes, "sudoku_digit_cnn",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       ["batch", 28, 28, 1])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT,
                                       ["batch", a["n_cls"]])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    import onnx
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path
