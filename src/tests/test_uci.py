"""Tests for the UCI part: data loading, gap splits, MAP training with learned noise,
scoring against observed test points.

    python -m pytest tests/test_uci.py -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gapuq import uci  # noqa: E402


def test_gap_split_is_middle_third():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    for d in range(3):
        tr, te = uci.gap_split(X, d)
        assert len(te) == 100 and len(tr) == 200
        assert len(np.intersect1d(tr, te)) == 0 and len(np.union1d(tr, te)) == 300
        # every test point lies strictly between the lower and upper training thirds
        lower = X[tr, d][X[tr, d] < np.median(X[:, d])]
        upper = X[tr, d][X[tr, d] > np.median(X[:, d])]
        assert X[te, d].min() > lower.max() and X[te, d].max() < upper.min()


def test_load_reads_index_files(tmp_path):
    folder = tmp_path / "yacht" / "data"
    folder.mkdir(parents=True)
    data = np.arange(20.0).reshape(5, 4)
    np.savetxt(folder / "data.txt", data)
    np.savetxt(folder / "index_features.txt", [0, 1, 2], fmt="%d")
    np.savetxt(folder / "index_target.txt", [3], fmt="%d")
    X, y = uci.load("yacht", str(tmp_path))
    assert np.array_equal(X, data[:, :3]) and np.array_equal(y, data[:, 3])


def test_standardiser_uses_training_statistics():
    X = np.array([[0.0, 1.0], [2.0, 1.0], [4.0, 1.0]])
    y = np.array([1.0, 2.0, 3.0])
    st = uci.Standardiser(X, y)
    assert np.allclose(st.x(X).mean(0), 0) and np.allclose(st.y(y).std(), 1)
    assert np.all(np.isfinite(st.x(X)))                 # constant column: no division by 0


def test_map_learns_noise_level():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, (300, 1))
    y = np.sin(2 * X[:, 0]) + 0.3 * rng.standard_normal(300)
    net = uci.MLP(n_in=1, n_hidden=50)
    theta, s = uci.train_map(net, X, y, omega=1.0, lr=0.01, epochs=200, seed=0)
    assert torch.isfinite(theta).all()
    assert 0.2 < s < 0.45, s                            # true noise sd 0.3


def test_score_observed_gaussian():
    pytest.importorskip("torch")
    from gapuq.evaluate import score_observed
    from gapuq.predictive import GaussianPredictive
    y = np.array([0.0, 3.0])
    pred = GaussianPredictive(mean=np.zeros(2), var=np.ones(2))
    sc = score_observed(pred, y)
    assert np.array_equal(sc["cov95"], [1.0, 0.0])       # 3 lies outside +-1.96
    assert np.allclose(sc["loglik"], [-0.5 * np.log(2 * np.pi), -0.5 * np.log(2 * np.pi) - 4.5])
