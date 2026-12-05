"""ASSLA: approximate self-supervised Laplace (Rodemann et al., Algorithm 2 and Section 4).

For a test input x and a candidate value y, with theta_hat the trained (MAP) weights:

    log p_ASSLA(y | x, D) = Delta_l(y) - 1/2 Delta_J
        Delta_l(y) = log p(y | x, theta_hat) - log p(y_hat | x, theta_hat)
        Delta_J    = log|J + g g^T / sigma^2| - log|J|

J is the generalised Gauss-Newton (GGN) curvature at theta_hat and g g^T / sigma^2 the GGN
curvature of the pseudo-observation (x, y), with g = d f(x) / d theta, as in Section 4 of
the paper and the authors' code. By the matrix determinant lemma,
Delta_J = log(1 + g^T J^-1 g / sigma^2).

By default (curvature_prior=True) J includes the prior, as in Algorithm 1. With
curvature_prior=False it is the curvature of the log-likelihood only plus a small jitter, as
in the derivation and the authors' code; Experiment 2a showed that in a network this makes
the result depend on the jitter. See train.curvature_from_jacobian. Either way Delta_J does not depend on y, so it cancels when
the density is normalised and ASSLA equals the plug-in.

Candidates follow the authors' code; see candidates.py for how the log-densities at
the candidates become a predictive distribution (grid by default, or the authors' KDE).
"""
import numpy as np
import torch

from .. import linalg
from ..candidates import GRID_N, GRID_SCALE, neighborhood_candidates, to_predictive

NAME = "ASSLA"


def curvature_term(post, theta, X_test, curvature_prior=True, jitter=1e-6):
    """-1/2 Delta_J per test input (NumPy): -1/2 (log|J + g g^T / sigma^2| - log|J|)."""
    G, _ = post.net.jacobian(theta, X_test)
    J = post.curvature(theta, curvature_prior, jitter)
    quad = torch.einsum("np,np->n", G, linalg.solve(J, G.T, "ASSLA: curvature at the MAP").T)
    return -0.5 * torch.log1p(quad / post.noise_sd ** 2).detach().numpy()


def log_ppd(post, theta, X_test, cands, curvature_prior=True, jitter=1e-6):
    """Unnormalised log-density at the candidates (NumPy), shape (n_test, n)."""
    f = post.net.predict(theta, X_test)
    delta_l = -0.5 * (cands - f[:, None]) ** 2 / post.noise_sd ** 2
    return delta_l + curvature_term(post, theta, X_test, curvature_prior, jitter)[:, None]


def predict(post, theta, X_test, n_candidates=GRID_N, scale=GRID_SCALE, density="grid",
            curvature_prior=True, jitter=1e-6):
    y_hat = post.net.predict(theta, X_test)
    cands = neighborhood_candidates(y_hat, post.y.numpy(), n=n_candidates, scale=scale)
    return to_predictive(cands, log_ppd(post, theta, X_test, cands, curvature_prior, jitter),
                         density)
