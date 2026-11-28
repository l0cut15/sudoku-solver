"""Synthetic digit dataset: render 1-9 in system TTF fonts, augment, save npz.

Class ids: 0..8 == digits 1..9 (blank cells are handled by OpenCV pixel
count in app/grid.py, not by the classifier).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"

FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]


def render_digit(digit: int, font_path: str, size: int, jitter_xy: int,
                 rng: np.random.Generator) -> np.ndarray:
    """White digit on black, 28x28, bbox centred, float32 in [0,1]."""
    scale = 2  # draw big then downsample for anti-aliasing
    img = Image.new("L", (56, 56), 0)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(font_path, 36)
    ox = int(rng.integers(-jitter_xy, jitter_xy + 1))
    oy = int(rng.integers(-jitter_xy, jitter_xy + 1))
    d.text((28 + ox, 28 + oy), str(digit), fill=255, font=f, anchor="mm")
    # tight bbox then re-centre so stroke mass sits centre
    bbox = img.getbbox()
    if bbox is None:
        return np.zeros((28, 28), np.float32)
    crop = img.crop(bbox)
    w, h = crop.size
    target = 20 * scale
    if max(w, h) > 0:
        r = target / max(w, h)
        crop = crop.resize((max(1, round(w * r)), max(1, round(h * r))),
                           Image.LANCZOS)
    canvas = Image.new("L", (target, target), 0)
    canvas.paste(crop, ((target - crop.size[0]) // 2,
                        (target - crop.size[1]) // 2))
    small = canvas.resize((28, 28), Image.LANCZOS)
    return np.asarray(small, np.float32) / 255.0


def make_split(n_per_class: int, rng: np.random.Generator,
               augment_fn=None) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for cls in range(9):
        digit = cls + 1
        for i in range(n_per_class):
            fp = FONTS[int(rng.integers(0, len(FONTS)))]
            x = render_digit(digit, fp, 28, int(rng.integers(0, 3)), rng)
            xs.append(x)
            ys.append(cls)
    x = np.stack(xs)[..., None].astype(np.float32)
    y = np.asarray(ys, np.int64)
    if augment_fn is not None:
        x = augment_fn(x, rng)
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def build(save_dir: Path | None = None) -> Path:
    """Generate train/test npz files; returns the dir."""
    from train.cnn_numpy import augment

    save_dir = save_dir or DATA
    save_dir.mkdir(parents=True, exist_ok=True)
    xtr, ytr = make_split(900, np.random.default_rng(101), augment)
    xte, yte = make_split(150, np.random.default_rng(202))  # held-out, clean
    np.savez_compressed(save_dir / "digits_train.npz", x=xtr, y=ytr)
    np.savez_compressed(save_dir / "digits_test.npz", x=xte, y=yte)
    print(f"train {xtr.shape} test {xte.shape} -> {save_dir}")
    return save_dir


if __name__ == "__main__":
    build()
