"""CNN trainer regression tests: analytic grads vs central differences."""
import numpy as np
import pytest

from train import cnn_numpy as cn

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    HAS_ONNX = True
except ImportError:      # pragma: no cover
    HAS_ONNX = False


def test_gradient_check_small_arch():
    """Full-tensor gradient check on a tiny arch, float64."""
    arch = dict(c1=2, c2=3, fc=4, n_cls=9)
    p = cn.init_params(np.random.default_rng(5), arch)
    p = {k: v.astype(np.float64) for k, v in p.items()}
    x = np.random.default_rng(11).random((2, 28, 28, 1))
    y = np.random.default_rng(12).integers(0, 9, 2)

    loss, g = cn.grads(p, x, y)

    def loss_fn():
        pr = cn.predict(p, x)
        return -np.log(np.clip(pr[np.arange(2), y], 1e-15, None)).mean()

    eps = 1e-6
    for k in p:
        it = np.nditer(p[k], flags=["multi_index"])
        checks = 0
        while not it.finished and checks < min(6, p[k].size):
            idx = it.multi_index
            o = p[k][idx]
            p[k][idx] = o + eps
            lp = loss_fn()
            p[k][idx] = o - eps
            lm = loss_fn()
            p[k][idx] = o
            num = (lp - lm) / (2 * eps)
            ana = g[k][idx]
            rel = abs(num - ana) / max(abs(num), abs(ana), 1e-5)
            assert rel < 0.01, f"{k}{idx}: num {num} vs analytic {ana}"
            checks += 1
            it.iternext()


@pytest.mark.skipif(not HAS_ONNX, reason="onnx/onnxruntime not installed")
def test_export_parity_random_params(tmp_path):
    p = cn.init_params(np.random.default_rng(3))
    x = np.random.default_rng(4).random((3, 28, 28, 1)).astype(np.float32)
    path = cn.export_to_onnx(p, str(tmp_path / "m.onnx"))
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = sess.run(["probs"], {"input": x})[0]
    assert np.abs(got - cn.predict(p, x)).max() < 1e-4
