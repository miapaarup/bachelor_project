"""Tests for the running example (src/gapuq/running_example.py).

Each test checks an identity or a known property, so a failure points at a specific
mistake rather than at a number that merely changed."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from gapuq import running_example as re

DATASETS = [(0, 0), (1, 1), (3, 2), (10, 8), (100, 80)]


@pytest.mark.parametrize("n,h", DATASETS)
def test_map_is_stationary(n, h):
    m = re.ScalarBernoulli(n, h)
    t_hat, J = re.map_newton(m)
    assert abs(m.grad(t_hat)) < 1e-10
    assert J == pytest.approx(m.hess(t_hat))


@pytest.mark.parametrize("n,h", DATASETS)
def test_evidence_against_scipy_quad(n, h):
    """Trapezoid on the grid vs adaptive quadrature."""
    m = re.ScalarBernoulli(n, h)
    ref, _ = quad(lambda t: np.exp(m.log_joint(t)), -40, 40, points=[re.map_newton(m)[0]],
                  limit=200, epsabs=0, epsrel=1e-12)
    assert re.log_evidence(m) == pytest.approx(np.log(ref), abs=1e-9)


@pytest.mark.parametrize("n,h", DATASETS)
def test_predictive_is_ratio_of_evidences(n, h):
    """p(y*=1|D) = Z(D, 1)/Z(D) = int sigmoid(theta) p(theta|D) dtheta."""
    m = re.ScalarBernoulli(n, h)
    assert re.exact_predictive(m) == pytest.approx(re.exact_predictive_direct(m), abs=1e-10)


def test_no_data_is_symmetric():
    """With no data and a prior symmetric around 0, every method gives 1/2."""
    m = re.ScalarBernoulli(0, 0)
    for name, f in re.METHODS.items():
        assert f(m) == pytest.approx(0.5, abs=1e-12), name


def test_hessian_does_not_depend_on_y():
    """Canonical link: L'' depends on n, not on h."""
    t = np.linspace(-3, 3, 7)
    assert np.allclose(re.ScalarBernoulli(5, 0).hess(t), re.ScalarBernoulli(5, 5).hess(t))


@pytest.mark.parametrize("n,h", DATASETS)
def test_assla_equals_plugin(n, h):
    m = re.ScalarBernoulli(n, h)
    assert re.assla(m) == pytest.approx(re.plugin(m), abs=1e-14)
    assert re.assla_terms(m, 0)["curvature"] == re.assla_terms(m, 1)["curvature"]


@pytest.mark.parametrize("n,h", DATASETS)
def test_ssla_is_ratio_of_laplace_evidences(n, h):
    m = re.ScalarBernoulli(n, h)
    for y in (0, 1):
        expected = re.laplace(m.add(y))[2] - re.laplace(m)[2]
        assert re.ssla_terms(m, y)["total"] == pytest.approx(expected, abs=1e-9)   # Newton tolerance


def test_ssla_with_exact_evidences_is_exact():
    """Replacing the Laplace evidences in SSLA by exact ones gives the exact predictive:
    the only approximation in SSLA is Laplace."""
    m = re.ScalarBernoulli(3, 2)
    lz = {y: re.log_evidence(m.add(y)) for y in (0, 1)}
    assert re._normalise(lz[0], lz[1]) == pytest.approx(re.exact_predictive(m), abs=1e-12)


def test_methods_converge_as_n_grows():
    """All approximations approach the exact predictive as n grows (fraction 0.8)."""
    errs = {}
    for n in (10, 1000):
        m = re.ScalarBernoulli(n, int(0.8 * n))
        ex = re.exact_predictive(m)
        errs[n] = {k: abs(f(m) - ex) for k, f in re.METHODS.items() if k != "exact"}
    for k in errs[10]:
        assert errs[1000][k] < errs[10][k], k


def test_plugin_is_overconfident():
    """Moderation: the exact predictive lies between 1/2 and the plug-in."""
    m = re.ScalarBernoulli(1, 1)
    assert 0.5 < re.exact_predictive(m) < re.plugin(m)


def test_vi_elbo_below_evidence():
    m = re.ScalarBernoulli(3, 2)
    _, _, elbo = re.vi_gaussian(m)
    assert elbo <= re.log_evidence(m) + 1e-12


def test_laplace_quadrature_matches_scipy():
    m = re.ScalarBernoulli(1, 1)
    mu, sd, _ = re.laplace(m)
    ref, _ = quad(lambda t: expit(t) * np.exp(-0.5 * ((t - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
                  -np.inf, np.inf)
    assert re.laplace_predictive(m) == pytest.approx(ref, abs=1e-10)


def test_hmc_matches_exact_posterior():
    m = re.ScalarBernoulli(1, 1)
    s, acc, rhat = re.hmc(m, n_samples=4000, n_burn=500, seed=1)
    mean, sd = re.exact_moments(m)
    assert rhat < 1.01
    assert acc > 0.8
    # Monte Carlo tolerance: about 5 standard errors for 16,000 correlated draws
    assert s.mean() == pytest.approx(mean, abs=0.05)
    assert s.std() == pytest.approx(sd, rel=0.05)
