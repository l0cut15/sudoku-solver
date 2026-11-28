"""Train the tiny digit CNN on the synthetic set and export model.onnx.

Run from repo root:  .venv/bin/python -m train.train_digits
Outputs: data/digits_model.npz + data/model.onnx + data/accuracy.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from train import cnn_numpy as cn
from train.dataset import DATA, build

EPOCHS = 6
BATCH = 64
LR = 2e-3


def accuracy(p, x, y, batch=512):
    correct = 0
    for i in range(0, len(y), batch):
        probs = cn.predict(p, x[i:i + batch])
        correct += int((probs.argmax(axis=1) == y[i:i + batch]).sum())
    return correct / len(y)


def main(model_path: Path | None = None, epochs: int = EPOCHS):
    if not (DATA / "digits_train.npz").exists():
        build()
    tr = np.load(DATA / "digits_train.npz")
    te = np.load(DATA / "digits_test.npz")
    xtr, ytr, xte, yte = tr["x"], tr["y"], te["x"], te["y"]

    rng = np.random.default_rng(42)
    p = cn.init_params(np.random.default_rng(7))
    st = cn.adam_init(p)
    t0 = time.time()
    step = 0
    acc_tr = acc_te = float("nan")
    for ep in range(epochs):
        perm = rng.permutation(len(ytr))
        for i in range(0, len(ytr), BATCH):
            idx = perm[i:i + BATCH]
            _, g = cn.grads(p, xtr[idx], ytr[idx])
            step += 1
            cn.adam_step(p, g, st, lr=LR, t=step)
        acc_tr = accuracy(p, xtr, ytr)
        acc_te = accuracy(p, xte, yte)
        print(f"epoch {ep + 1}/{epochs}  train {acc_tr:.4f}  "
              f"held-out {acc_te:.4f}  ({time.time() - t0:.0f}s)")

    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "digits_model.npz", **p)
    mp = model_path or (DATA / "model.onnx")
    cn.export_to_onnx(p, str(mp))
    stats = {"held_out_acc": acc_te, "train_acc": acc_tr,
             "epochs": epochs, "n_train": len(ytr), "n_test": len(yte)}
    (DATA / "accuracy.json").write_text(json.dumps(stats, indent=2))
    print(f"saved {mp}  held-out acc {acc_te:.4f}")
    return p, stats


if __name__ == "__main__":
    main()
