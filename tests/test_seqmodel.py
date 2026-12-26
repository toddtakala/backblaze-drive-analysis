import numpy as np
import pytest

torch = pytest.importorskip("torch")
from bbrel import seqmodel  # noqa: E402


def _data(n=600, L=12, C=21, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, L, C)).astype(np.float32)
    X[:, :, -1] = 1.0
    y = np.zeros(n, bool)
    y[: n // 5] = True
    X[y, -3:, 0] += 3.0                     # positives: a late rise in channel 0
    S = seqmodel.static_features(np.array(["Seagate", "WDC"] * (n // 2)), np.full(n, 8.0))
    return X, S, y, np.ones(n)


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_learns_a_late_rise(kind):
    X, S, y, w = _data()
    idx = np.arange(len(y))
    mean, std = seqmodel.channel_stats(X, idx, 10, n=500)
    norm = seqmodel.Norm(mean, std)
    net = (seqmodel.GRUNet(21, S.shape[1], norm, hidden=16) if kind == "gru"
           else seqmodel.TransformerNet(21, S.shape[1], norm, 12, d=16, patch=3))
    net, curve = seqmodel.fit(net, X, S, y, w, idx[::2], idx[1::2], 12, epochs=12, batch=32, lr=3e-3, log=lambda m: None)
    assert max(curve) > 0.9
    assert len(seqmodel.logits(net, X, S, idx[:7], 12)) == 7


def test_offset_and_static():
    assert seqmodel.to_probability(np.array([0.0]), 1.0)[0] == pytest.approx(0.5)
    assert seqmodel.to_probability(np.array([0.0]), 0.01)[0] == pytest.approx(1 / 101)
    s = seqmodel.static_features(np.array(["Seagate", "HGST", "Other"]), np.array([4.0, 8.0, 16.0]))
    assert s[:, :3].tolist() == [[0, 0, 0], [0, 0, 1], [0, 0, 0]] and s[2, 3] == pytest.approx(np.log(16))
