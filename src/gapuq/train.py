"""Posterior and MAP training.

The negative log posterior (up to a constant) is

    L(theta) = sum_n (y_n - f(x_n))^2 / (2 sigma^2) + sum_p theta_p^2 / (2 v_p),

with a known noise level sigma and prior variances v (squared error + L2 penalty).
Training follows Foong et al. (2019): Adam, learning rate 1e-3, 20,000 full-batch steps.
The final gradient norm is returned as a diagnostic.
"""
from dataclasses import dataclass

import torch

from .mlp import MLP


@dataclass
class Posterior:
    """Everything that defines the (unnormalised) posterior. X, y and prior_var may be
    given as NumPy arrays; they are stored as tensors."""
    net: MLP
    X: torch.Tensor
    y: torch.Tensor
    noise_sd: float
    prior_var: torch.Tensor

    def __post_init__(self):
        self.X = torch.as_tensor(self.X)
        self.y = torch.as_tensor(self.y)
        self.prior_var = torch.as_tensor(self.prior_var)

    def loss(self, theta):
        """L(theta). theta (P,) -> scalar, or (C, P) -> (C,) for C networks at once."""
        r = self.y - self.net.forward(theta, self.X)
        return 0.5 * (r ** 2).sum(-1) / self.noise_sd ** 2 + 0.5 * (theta ** 2 / self.prior_var).sum(-1)

    def grad(self, theta):
        theta = theta.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(self.loss(theta), theta)
        return g

    def ggn(self, theta):
        """Generalised Gauss-Newton matrix of L at theta (the curvature used by Laplace):
        J^T J / sigma^2 + diag(1 / v), with J the Jacobian of the outputs."""
        J, _ = self.net.jacobian(theta, self.X)
        return J.T @ J / self.noise_sd ** 2 + torch.diag(1 / self.prior_var)

    def curvature(self, theta, curvature_prior=True, jitter=1e-6):
        """Curvature used by ASSLA and SSLA: see curvature_from_jacobian."""
        J, _ = self.net.jacobian(theta, self.X)
        return curvature_from_jacobian(J, self.noise_sd, self.prior_var, curvature_prior, jitter)


def curvature_from_jacobian(J, noise_sd, prior_var, curvature_prior=True, jitter=1e-6):
    """GGN curvature from output Jacobians J, shape (..., N, P).

    curvature_prior=True (default): curvature of the log-posterior, J^T J / sigma^2 + diag(1 / v),
        as in Algorithm 1 of the paper and in classical Laplace (post.ggn). Experiment 2a
        showed that the alternative below depends on the jitter in a network.

    curvature_prior=False: curvature of the log-likelihood only,
        J^T J / sigma^2 + jitter * I.
    This follows the derivation of Rodemann et al. (a Laplace expansion of the
    log-likelihood, with the prior entering only through its values, which gives the
    "prior modularity") and the authors' code (Fisher/GGN without the prior). With more
    weights than data points J^T J is singular, so a small jitter is added, as in the
    authors' code (1e-6). The jitter acts like a very weak prior in the directions the
    data do not determine."""
    G = J.transpose(-1, -2) @ J / noise_sd ** 2
    if curvature_prior:
        return G + torch.diag(1 / torch.as_tensor(prior_var, dtype=G.dtype))
    return G + jitter * torch.eye(G.shape[-1], dtype=G.dtype)


def adam(loss_fn, theta, steps=20_000, lr=1e-3):
    """Full-batch Adam on loss_fn, starting from theta (a copy is made).

    theta may have a leading batch dimension (C, P) with loss_fn returning C losses: the
    summed loss is minimised, and since Adam acts element-wise and the losses do not
    share parameters, this is exactly C independent Adam runs."""
    p = theta.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([p], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(p).sum().backward()
        opt.step()
    return p.detach()


def train_map(post: Posterior, seed: int, adam_steps=20_000, lr=1e-3):
    """MAP estimate from a random initialisation. Returns (theta, info)."""
    theta = adam(post.loss, post.net.init_params(seed), steps=adam_steps, lr=lr)
    if not torch.isfinite(theta).all():
        raise FloatingPointError(f"MAP training (seed {seed}) produced NaN/inf weights")
    return theta, {"loss": float(post.loss(theta)),
                   "grad_norm": float(post.grad(theta).norm())}
