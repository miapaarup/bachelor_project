"""SSLA: self-supervised Laplace (Rodemann et al., eq. 12 and Algorithm 1).

For a test input x and a candidate value y:
  1. add the pseudo-observation (x, y) to the training data and retrain, starting from
     the trained weights theta_hat:
         theta_tilde(y) ~ argmin L_y(theta),   L_y(theta) = L(theta) + (y - f(x; theta))^2 / (2 sigma^2)
     where L is the training objective (negative log likelihood + negative log prior);
  2. compare the fit before and after (eq. 12):
         log p_SSLA(y | x, D) = -[L_y(theta_tilde) - L(theta_hat)]
                                - 1/2 [log|J_y(theta_tilde)| - log|J(theta_hat)|]
     The first bracket contains the likelihood and prior terms of eq. 12. J and J_y are the
     generalised Gauss-Newton (GGN) curvatures of L and L_y, including the prior.

Algorithm 1 read literally refits once, at the network's own prediction y_hat; that would
equal the plug-in. Eq. (12) and the authors' code refit for every candidate y, as here.

Retraining: refit_steps full-batch Adam steps (fresh Adam state) from theta_hat, with the
same learning rate as the original training. L(theta_hat) and log|J(theta_hat)| do not
depend on y and cancel when the density is normalised, so they are left out below.

All retrainings (every test input x every candidate) are independent. They are run
`batch` at a time as one stacked parameter tensor; because Adam acts element-wise, this
gives exactly the same result as running them one after another, only faster.

Candidates follow the authors' code; see candidates.py for how the log-densities at
the candidates become a predictive distribution (grid by default, or the authors' KDE).
"""
import numpy as np
import torch

from .. import linalg
from ..candidates import GRID_N, GRID_SCALE, neighborhood_candidates, to_predictive
from ..train import adam

NAME = "SSLA"


def log_ppd(post, theta, X_test, cands, refit_steps=1000, lr=1e-3, batch=400, progress=False):
    """Unnormalised log-density at the candidates (NumPy), shape (n_test, n).

    If the model can compute its MAP in closed form (a linear model: least squares with
    the prior as ridge penalty), the refit is computed exactly that way instead of with
    Adam, as in the authors' linear-regression code."""
    closed_form = getattr(post.net, "map_closed_form", None)
    n_test, n = cands.shape
    sigma2 = post.noise_sd ** 2
    x_new = torch.as_tensor(X_test).repeat_interleave(n, dim=0)     # (n_test*n, D)
    y_new = torch.as_tensor(cands).reshape(-1)                       # (n_test*n,)
    out = np.empty(n_test * n)
    for s in range(0, n_test * n, batch):
        xb, yb = x_new[s:s + batch], y_new[s:s + batch]
        C = len(yb)

        def loss_aug(Theta):                      # L_y(theta) for each of the C networks
            r_new = yb - post.net.forward(Theta, xb[:, None, :]).squeeze(-1)
            return post.loss(Theta) + 0.5 * r_new ** 2 / sigma2

        if closed_form is not None:
            Theta = closed_form(post, xb, yb)
        else:
            Theta = adam(loss_aug, theta.repeat(C, 1), steps=refit_steps, lr=lr)
        if not torch.isfinite(Theta).all():
            raise FloatingPointError("SSLA: a refit produced NaN/inf weights "
                                     f"(candidates {s} to {s + C - 1})")
        with torch.no_grad():
            L = loss_aug(Theta)
        # GGN of the augmented data at each retrained network
        J = torch.cat([post.net.jacobian_batched(Theta, post.X),
                       post.net.jacobian_batched(Theta, xb[:, None, :])], dim=1)   # (C, N+1, P)
        G = J.transpose(-1, -2) @ J / sigma2 + torch.diag(1 / post.prior_var)
        logdet = linalg.logdet(G, f"SSLA: GGN after refit (candidates {s} to {s + C - 1})")
        out[s:s + C] = (-L - 0.5 * logdet).detach().numpy()
        if progress:
            print(f"  SSLA: {s + C}/{n_test * n} refits done", flush=True)
    return out.reshape(n_test, n)


def predict(post, theta, X_test, n_candidates=GRID_N, scale=GRID_SCALE, density="grid",
            refit_steps=1000, lr=1e-3, batch=400, progress=False):
    y_hat = post.net.predict(theta, X_test)
    cands = neighborhood_candidates(y_hat, post.y.numpy(), n=n_candidates, scale=scale)
    lp = log_ppd(post, theta, X_test, cands, refit_steps=refit_steps, lr=lr, batch=batch,
                 progress=progress)
    return to_predictive(cands, lp, density)
