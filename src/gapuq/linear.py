"""Bayesian linear regression as a model with the same interface as the network (mlp.py),
so that Experiment 1 runs through exactly the same method code as Experiments 2 and 3.

    f(x; theta) = theta_0 + theta_1 x,   prior theta ~ N(0, v I)

For a linear model with Gaussian noise, the posterior is Gaussian and known in closed
form (e.g. Bishop, 2006, Sec. 3.3):

    precision A = Phi^T Phi / sigma^2 + I / v,     mean m = A^-1 Phi^T y / sigma^2,
    predictive  p(y | x, D) = N(phi(x)^T m,  phi(x)^T A^-1 phi(x) + sigma^2),

with Phi the design matrix (rows phi(x_n) = [1, x_n]). The MAP equals the posterior mean
m (least squares with a ridge penalty 1/v), so it is computed directly, and so is the
SSLA refit (map_closed_form).
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch.func import jacfwd, vmap

from . import linalg


@dataclass(frozen=True)
class LinearModel:
    prior_variance: float = 1e6

    n_params = 2

    def features(self, X):
        """phi(x) = [1, x]; X (..., N, 1) -> (..., N, 2)."""
        X = X if torch.is_tensor(X) else torch.as_tensor(X)
        return torch.cat([torch.ones_like(X[..., :1]), X[..., :1]], dim=-1)

    def forward(self, theta, X):
        """Same shapes as MLP.forward: theta (P,) or (C, P); X (N, 1) or (C, N, 1)."""
        return (self.features(X) * theta[..., None, :]).sum(-1)

    def predict(self, theta, X) -> np.ndarray:
        with torch.no_grad():
            return self.forward(torch.as_tensor(theta), X).numpy()

    def jacobian(self, theta, X):
        X = X if torch.is_tensor(X) else torch.as_tensor(X)
        return jacfwd(self.forward, argnums=0)(theta, X), self.forward(theta, X)

    def jacobian_batched(self, Theta, X):
        X = X if torch.is_tensor(X) else torch.as_tensor(X)
        in_dims = (0, None) if X.dim() == 2 else (0, 0)
        return vmap(jacfwd(self.forward, argnums=0), in_dims=in_dims,
                    chunk_size=1024)(Theta, X)

    def prior_var(self):
        return torch.full((self.n_params,), self.prior_variance)

    # ------------------------------------------------------------ closed form
    def map_closed_form(self, post, x_new=None, y_new=None):
        """MAP of the posterior post, optionally with extra observations: one extra
        point (x_new[c], y_new[c]) per row c, giving C MAPs at once (the SSLA refits).
        Returns theta (P,) without extra points, or (C, P) with them."""
        s2 = post.noise_sd ** 2
        Phi = self.features(post.X)
        A = Phi.T @ Phi / s2 + torch.diag(1 / post.prior_var)
        b = Phi.T @ post.y / s2
        if x_new is None:
            return linalg.solve(A, b[:, None], "linear model: posterior precision")[:, 0]
        phi = self.features(torch.as_tensor(x_new)[:, None, :])[:, 0, :]          # (C, P)
        A_c = A + phi[:, :, None] * phi[:, None, :] / s2
        b_c = b + phi * torch.as_tensor(y_new)[:, None] / s2
        return linalg.solve(A_c, b_c[..., None], "linear model: refit precision")[..., 0]

    def exact_predictive(self, post, X_test):
        """Exact posterior predictive mean and variance (NumPy)."""
        s2 = post.noise_sd ** 2
        Phi = self.features(post.X)
        A = Phi.T @ Phi / s2 + torch.diag(1 / post.prior_var)
        phi = self.features(torch.as_tensor(X_test))
        mean = phi @ self.map_closed_form(post)
        var = torch.einsum("np,pq,nq->n", phi, linalg.inverse(A, "linear model: posterior precision"), phi) + s2
        return mean.numpy(), var.numpy()
