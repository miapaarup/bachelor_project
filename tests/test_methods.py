"""Checks of the methods against cases where the right answer is known.

Bayesian linear regression (a model that is linear in its weights, here cubic
polynomial features) has an exact Gaussian predictive in closed form:
    mean = phi(x)^T theta_hat,  var = phi(x)^T A^-1 phi(x) + sigma^2,
    A = Phi^T Phi / sigma^2 + diag(1 / v).
In this case, at the candidate values (up to a constant per test input):
  * SSLA's log-density equals the exact log predictive density (if the refit converges),
  * ASSLA's log-density equals the plug-in log-likelihood: its curvature term does not
    depend on y (Experiment 1 of the thesis).
The KDE step and the grid summaries are checked separately.

    python tests/test_methods.py
"""
import os
import sys

import numpy as np
import torch
from scipy.stats import norm
from torch.func import jacfwd, vmap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gapuq.candidates import (GRID_N, GRID_SCALE, grid_predictive, kde_predictive,  # noqa: E402
                              neighborhood_candidates)
from gapuq.data import SINE_TWO_CLUSTERS  # noqa: E402
from gapuq.methods import METHODS, assla, ssla  # noqa: E402
from gapuq.mlp import MLP  # noqa: E402
from gapuq.predictive import GridPredictive  # noqa: E402
from gapuq.train import Posterior, train_map  # noqa: E402


class PolynomialModel:
    """f(x) = sum_k theta_k x^k, k = 0..degree: same interface as MLP."""

    def __init__(self, degree=3, prior_sd=2.0):
        self.n_params = degree + 1
        self._prior_sd = prior_sd

    def features(self, X):
        if not torch.is_tensor(X):
            X = torch.as_tensor(X)
        return X[..., :1] ** torch.arange(self.n_params, dtype=X.dtype)

    def forward(self, theta, X):
        return (self.features(X) * theta[..., None, :]).sum(-1)

    def predict(self, theta, X):
        with torch.no_grad():
            return self.forward(torch.as_tensor(theta), X).numpy()

    def jacobian(self, theta, X):
        X = X if torch.is_tensor(X) else torch.as_tensor(X)
        return jacfwd(self.forward, argnums=0)(theta, X), self.forward(theta, X)

    def jacobian_batched(self, Theta, X):
        if not torch.is_tensor(X):
            X = torch.as_tensor(X)
        in_dims = (0, None) if X.dim() == 2 else (0, 0)
        return vmap(jacfwd(self.forward, argnums=0), in_dims=in_dims)(Theta, X)

    def prior_var(self):
        return torch.full((self.n_params,), self._prior_sd ** 2)


def linear_setup():
    model = PolynomialModel()
    X, y = SINE_TWO_CLUSTERS.sample_train(0)
    post = Posterior(model, X, y, 0.1, model.prior_var())
    A = post.ggn(torch.zeros(model.n_params)).numpy()   # = exact posterior precision here
    Phi = model.features(X).numpy()
    theta = np.linalg.solve(A, Phi.T @ y / 0.01)          # exact MAP
    X_test = np.linspace(-2, 2, 5)[:, None]
    Phit = model.features(X_test).numpy()
    exact_mean = Phit @ theta
    exact_sd = np.sqrt(np.einsum("np,pq,nq->n", Phit, np.linalg.inv(A), Phit) + 0.01)
    cands = neighborhood_candidates(exact_mean, y)
    return post, torch.as_tensor(theta), X_test, exact_mean, exact_sd, cands


def centred(lp):
    """Remove the per-test-input constant from log-densities."""
    return lp - lp.mean(axis=1, keepdims=True)


def test_candidates_follow_authors_code():
    y_hat, y_train = np.array([0.3, -1.0]), np.array([0.0, 1.0, 2.0, 5.0])
    c = neighborhood_candidates(y_hat, y_train, n=20, scale=1.96)
    s = np.std(y_train)                             # torch .std(unbiased=False)
    assert c.shape == (2, 20)
    assert np.allclose(c[:, 0], y_hat - 1.96 * s) and np.allclose(c[:, -1], y_hat + 1.96 * s)
    assert np.allclose(np.diff(c, axis=1), 2 * 1.96 * s / 19)


def test_linear_assla_is_plugin_at_candidates():
    post, theta, X_test, m, _, cands = linear_setup()
    lp = assla.log_ppd(post, theta, X_test, cands)
    assert np.allclose(centred(lp), centred(norm.logpdf(cands, m[:, None], 0.1)))


def test_linear_ssla_is_exact_at_candidates():
    post, theta, X_test, m, s, cands = linear_setup()
    lp = ssla.log_ppd(post, theta, X_test, cands, refit_steps=1000)
    exact = norm.logpdf(cands, m[:, None], s[:, None])
    assert np.allclose(centred(lp), centred(exact), atol=0.05), np.abs(centred(lp) - centred(exact)).max()


def test_linear_ssla_exact_with_prior_in_or_out():
    """In a linear model the curvature does not depend on y, so leaving the prior out of
    the curvature (default) or putting it in (Algorithm 1) gives the same, exact SSLA."""
    post, theta, X_test, m, s, cands = linear_setup()
    exact = centred(norm.logpdf(cands, m[:, None], s[:, None]))
    for cp in (False, True):
        lp = ssla.log_ppd(post, theta, X_test, cands, refit_steps=1000, curvature_prior=cp)
        assert np.allclose(centred(lp), exact, atol=0.05), (cp, np.abs(centred(lp) - exact).max())


def test_ssla_curvature_versions_share_refits():
    """Scoring several curvature versions from one set of refits (Experiment 2a) gives the
    same log-densities as separate runs."""
    post, theta, X_test, _, _, cands = linear_setup()
    versions = [(False, 1e-6), (False, 1e-4), (True, 0.0)]
    multi = ssla.log_ppd(post, theta, X_test, cands, refit_steps=200, curvatures=versions)
    for cp, jit in versions:
        single = ssla.log_ppd(post, theta, X_test, cands, refit_steps=200,
                              curvature_prior=cp, jitter=jit)
        assert np.allclose(multi[(cp, jit)], single), (cp, jit)


def test_assla_is_plugin_with_prior_in_or_out():
    post, theta, X_test, m, _, cands = linear_setup()
    for cp in (False, True):
        lp = assla.log_ppd(post, theta, X_test, cands, curvature_prior=cp)
        assert np.allclose(centred(lp), centred(norm.logpdf(cands, m[:, None], 0.1))), cp


def test_linear_model_closed_form():
    """Experiment 1's model: MAP, refits and SSLA in closed form, against the exact
    Bayesian predictive (and ASSLA against the plug-in)."""
    from gapuq.linear import LinearModel
    rng = np.random.default_rng(0)
    x = rng.uniform(-5, 5, 10)
    y = 3 + 5 * x + 10 * rng.standard_normal(10)
    model = LinearModel()
    post = Posterior(model, x[:, None], y, 10.0, model.prior_var())
    theta = model.map_closed_form(post)
    assert torch.allclose(post.grad(theta), torch.zeros(2), atol=1e-8)       # it is the MAP
    X_test = np.linspace(-15, 15, 7)[:, None]
    m, v = model.exact_predictive(post, X_test)
    cands = neighborhood_candidates(m, y, n=41, scale=8.0)
    lp = ssla.log_ppd(post, theta, X_test, cands)
    exact = norm.logpdf(cands, m[:, None], np.sqrt(v)[:, None])
    assert np.allclose(centred(lp), centred(exact), atol=1e-6)
    lp_a = assla.log_ppd(post, theta, X_test, cands)
    assert np.allclose(centred(lp_a), centred(norm.logpdf(cands, m[:, None], 10.0)), atol=1e-8)


def test_hmc_matches_exact_linear_posterior():
    """HMC (via hamiltorch) on Bayesian linear regression, where the exact posterior
    predictive is known. Larger steps than Foong et al.'s, so that the test is quick."""
    try:
        import hamiltorch  # noqa: F401
    except ImportError:
        print("    (hamiltorch not installed: HMC test skipped)")
        return
    from gapuq.linear import LinearModel
    from gapuq.methods import hmc
    rng = np.random.default_rng(1)
    x = rng.uniform(-5, 5, 30)
    y = 3 + 5 * x + rng.standard_normal(30)
    model = LinearModel(prior_variance=10.0)
    post = Posterior(model, x[:, None], y, 1.0, model.prior_var())
    theta = model.map_closed_form(post)
    X_test = np.array([[-8.0], [0.0], [8.0]])
    p = hmc.predict(post, theta, X_test, n_burn=500, n_keep=4000, thin=4,
                    step_range=(0.02, 0.05), leapfrog_range=(10, 20))
    m, v = model.exact_predictive(post, X_test)
    assert np.allclose(p.mean, m, atol=0.1 * np.sqrt(v).min()), (p.mean, m)
    assert np.allclose(p.sd, np.sqrt(v), rtol=0.05), (p.sd, np.sqrt(v))
    assert p.info["rhat_max"] < 1.05, p.info


def test_kde_predictive():
    """Mean = weighted mean of the candidates; sd^2 = weighted variance + bandwidth^2."""
    cands = np.linspace(-2, 2, 20)[None, :]
    logp = norm.logpdf(cands, 0.3, 0.5)
    p = kde_predictive(cands, logp)
    w = np.exp(logp[0]) / np.exp(logp[0]).sum()
    assert np.isclose(p.mean[0], np.sum(w * cands[0]), atol=1e-3)
    assert np.isclose(p.sd[0], np.sqrt(p.info["candidate_sd"][0] ** 2 + p.info["bandwidth"][0] ** 2),
                      rtol=1e-3)


def test_default_grid_resolution():
    """The default grid resolves distributions from the noise width (0.1) up to sd 1.0:
    sd and 95% interval within 1% of the exact values, NLL within 0.01. (Wider ones are
    cut off by the range; that shows up in the edge-weight diagnostic.)"""
    _, y = SINE_TWO_CLUSTERS.sample_train(0)
    for sd in (0.1, 0.5, 1.0):
        c = neighborhood_candidates(np.array([0.2]), y, n=GRID_N, scale=GRID_SCALE)
        p = grid_predictive(c, norm.logpdf(c, 0.2, sd))
        lo, hi = p.interval(0.95)
        assert abs(p.sd[0] / sd - 1) < 0.01, (sd, p.sd)
        assert abs((hi - lo)[0] / (2 * 1.959964 * sd) - 1) < 0.01, (sd, hi - lo)
        exact = 0.5 * np.log(2 * np.pi * sd ** 2) + (0.1 ** 2 + 0.05 ** 2) / (2 * sd ** 2)
        assert abs(p.expected_nll(np.array([0.25]), 0.1)[0] - exact) < 0.01, sd


def test_expected_nll_of_grid_matches_closed_form():
    """Grid predictive NLL (quadrature + interpolation) against the Gaussian formula."""
    m, s = np.array([0.0, 1.0]), np.array([0.2, 0.5])
    ygrid = m[:, None] + np.linspace(-8, 8, 2001)[None, :] * s[:, None]
    p = GridPredictive(ygrid=ygrid, logp=norm.logpdf(ygrid, m[:, None], s[:, None]))
    true_mean, true_sd = m + 0.05, 0.1
    exact = 0.5 * np.log(2 * np.pi * s ** 2) + (true_sd ** 2 + (true_mean - m) ** 2) / (2 * s ** 2)
    assert np.allclose(p.expected_nll(true_mean, true_sd), exact, atol=1e-4)


def test_mlp_assla_is_plugin_at_candidates():
    """For the network too, ASSLA's log-density is the plug-in log-likelihood plus a
    constant per test input."""
    net = MLP(1, 10)
    X, y = SINE_TWO_CLUSTERS.sample_train(0)
    post = Posterior(net, X, y, 0.1, net.prior_var())
    theta, _ = train_map(post, seed=0, adam_steps=2000)
    X_test = np.linspace(-2, 2, 7)[:, None]
    f = net.predict(theta, X_test)
    cands = neighborhood_candidates(f, y)
    lp = assla.log_ppd(post, theta, X_test, cands)
    assert np.allclose(centred(lp), centred(norm.logpdf(cands, f[:, None], 0.1)))
    # and with the default grid, its predictive sd is the noise sd, as for the plug-in
    p = assla.predict(post, theta, X_test)
    assert np.allclose(p.sd, 0.1, rtol=0.01), p.sd


def test_methods_run_on_mlp():
    net = MLP(1, 10)
    X, y = SINE_TWO_CLUSTERS.sample_train(0)
    post = Posterior(net, X, y, 0.1, net.prior_var())
    theta, _ = train_map(post, seed=0, adam_steps=200)
    X_test = np.array([[0.0], [1.5]])
    for name in ("assla", "ssla"):
        for density in ("grid", "kde"):
            kw = {"refit_steps": 5} if name == "ssla" else {}
            p = METHODS[name].predict(post, theta, X_test, n_candidates=20, density=density, **kw)
            assert np.all(np.isfinite(p.sd)), (name, density)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
