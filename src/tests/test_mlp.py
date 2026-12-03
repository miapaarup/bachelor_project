"""Checks of the network and training code.

    python tests/test_mlp.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gapuq.data import SINE_TWO_CLUSTERS  # noqa: E402
from gapuq.mlp import MLP  # noqa: E402
from gapuq.train import Posterior, adam  # noqa: E402


def fd_jacobian(fun, theta, eps=1e-6):
    cols = []
    for p in range(theta.numel()):
        e = torch.zeros_like(theta); e[p] = eps
        cols.append((fun(theta + e) - fun(theta - e)) / (2 * eps))
    return torch.stack(cols, dim=-1)


def setup(n_in=2, n_hidden=7, n=5):
    net = MLP(n_in=n_in, n_hidden=n_hidden)
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(net.n_params, generator=g)
    X = torch.randn(n, n_in, generator=g)
    return net, theta, X


def test_double_precision():
    net, theta, X = setup()
    assert theta.dtype == torch.float64 and net.forward(theta, X).dtype == torch.float64


def test_jacobian():
    net, theta, X = setup()
    J, f = net.jacobian(theta, X)
    assert torch.allclose(f, net.forward(theta, X))
    assert torch.allclose(J, fd_jacobian(lambda t: net.forward(t, X), theta), atol=1e-7)


def test_batched_forward_and_jacobian():
    """C networks at once give the same as one at a time, with shared or own inputs."""
    net, _, X = setup()
    Theta = torch.randn(3, net.n_params, generator=torch.Generator().manual_seed(1))
    Xc = torch.randn(3, 1, 2, generator=torch.Generator().manual_seed(2))
    assert torch.allclose(net.forward(Theta, X), torch.stack([net.forward(t, X) for t in Theta]))
    assert torch.allclose(net.forward(Theta, Xc).squeeze(-1),
                          torch.stack([net.forward(t, x)[0] for t, x in zip(Theta, Xc)]))
    assert torch.allclose(net.jacobian_batched(Theta, X),
                          torch.stack([net.jacobian(t, X)[0] for t in Theta]))
    assert torch.allclose(net.jacobian_batched(Theta, Xc),
                          torch.stack([net.jacobian(t, x)[0] for t, x in zip(Theta, Xc)]))


def test_gradient():
    net = MLP()
    X, y = SINE_TWO_CLUSTERS.sample_train(0)
    post = Posterior(net, X, y, 0.1, net.prior_var())
    theta = net.init_params(0)
    g_fd = fd_jacobian(lambda t: post.loss(t)[None], theta)[0]
    assert torch.allclose(post.grad(theta), g_fd, rtol=1e-5, atol=1e-4)


def test_batched_adam_equals_separate_runs():
    """Training C networks as one stacked tensor = C separate Adam runs."""
    net = MLP(1, 10)
    X, y = SINE_TWO_CLUSTERS.sample_train(0)
    post = Posterior(net, X, y, 0.1, net.prior_var())
    Theta0 = torch.stack([net.init_params(s) for s in range(3)])
    together = adam(post.loss, Theta0, steps=200)
    separate = torch.stack([adam(post.loss, t, steps=200) for t in Theta0])
    assert torch.allclose(together, separate, atol=1e-10)


def test_regions():
    lab = SINE_TWO_CLUSTERS.region_of(np.array([-1.5, -0.8, 0.0, 0.7, 1.5]))
    assert list(lab) == ["outside", "data", "between", "data", "outside"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
