"""Running example for the theory chapter: one scalar parameter, Gaussian prior,
Bernoulli observations (suggested by the supervisor).

    theta ~ N(0, s^2),     y_i | theta ~ Bernoulli(sigmoid(theta)),   i = 1..n

The data enter only through n and the number of ones h (sufficient statistics), so a data
set is the pair (n, h). The prior is not conjugate to the likelihood, so the posterior is
not Gaussian and every approximation of the thesis (MCMC, VI, Laplace, SSLA, ASSLA) can be
compared with the exact answer, which is a one-dimensional integral computed by
quadrature.

Quantities, with L(theta) = -log p(D | theta) - log pi(theta) (negative log joint):
    L(theta)   = -h log sigmoid(theta) - (n - h) log(1 - sigmoid(theta))
                 + theta^2 / (2 s^2) + log(s sqrt(2 pi))
    L'(theta)  = theta / s^2 - (h - n p),            p = sigmoid(theta)
    L''(theta) = 1 / s^2 + n p (1 - p)
The Hessian L'' does not depend on the observed values y_i, only on n. This is the
canonical-link property of logistic regression (e.g. Bishop, 2006, Sec. 4.3.3), so here
the exact Hessian and the generalised Gauss-Newton matrix coincide.

Posterior predictive. For a new observation y* in {0, 1},
    p(y* | D) = p(D, y*) / p(D) = Z(n + 1, h + y*) / Z(n, h),
the ratio of the evidences after and before adding y*. This identity is what SSLA
approximates: it replaces both evidences by their Laplace approximations (Rodemann et al.,
eq. 12). ASSLA additionally evaluates everything at the original MAP (Algorithm 2).

All functions use NumPy/SciPy in float64; nothing depends on the network code.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp

LOG_2PI = np.log(2 * np.pi)


# ============================================================================ model
@dataclass(frozen=True)
class ScalarBernoulli:
    n: int                 # number of observations
    h: int                 # number of ones
    prior_sd: float = 3.0

    def __post_init__(self):
        if not 0 <= self.h <= self.n:
            raise ValueError(f"need 0 <= h <= n, got n={self.n}, h={self.h}")

    def add(self, y: int) -> "ScalarBernoulli":
        """The same model with one more observation y (the pseudo-observation of SSLA)."""
        if y not in (0, 1):
            raise ValueError("y must be 0 or 1")
        return ScalarBernoulli(self.n + 1, self.h + y, self.prior_sd)

    # ------------------------------------------------------------- densities
    def log_prior(self, t):
        t = np.asarray(t, float)
        return -0.5 * t ** 2 / self.prior_sd ** 2 - np.log(self.prior_sd) - 0.5 * LOG_2PI

    def log_lik(self, t):
        """log p(D | theta); log_expit is used for numerical stability."""
        t = np.asarray(t, float)
        return self.h * log_expit(t) + (self.n - self.h) * log_expit(-t)

    def log_joint(self, t):
        return self.log_lik(t) + self.log_prior(t)

    def neg_log_joint(self, t):            # L(theta)
        return -self.log_joint(t)

    def grad(self, t):                     # L'(theta)
        return t / self.prior_sd ** 2 - (self.h - self.n * expit(t))

    def hess(self, t):                     # L''(theta), independent of the y_i
        p = expit(t)
        return 1 / self.prior_sd ** 2 + self.n * p * (1 - p)


# ============================================================================ exact
def theta_grid(model, num=40001):
    """Grid for quadrature. The posterior is log-concave and its curvature is at least
    that of the prior, so a window of +-12 prior sds around the MAP (at least +-25) holds
    all of its mass."""
    t_hat, _ = map_newton(model)
    half_width = max(25.0, 12 * model.prior_sd)
    return np.linspace(t_hat - half_width, t_hat + half_width, num)


def log_evidence(model, grid=None):
    """log p(D) = log int p(D | theta) pi(theta) dtheta, by the trapezoidal rule."""
    t = theta_grid(model) if grid is None else grid
    lj = model.log_joint(t)
    dt = t[1] - t[0]
    w = np.full(t.shape, np.log(dt))
    w[[0, -1]] = np.log(dt / 2)
    return float(logsumexp(lj + w))


def exact_posterior(model, t):
    """Normalised posterior density p(theta | D) on the points t."""
    return np.exp(model.log_joint(t) - log_evidence(model))


def exact_predictive(model):
    """p(y* = 1 | D) as the ratio of evidences Z(n+1, h+1) / Z(n, h)."""
    return float(np.exp(log_evidence(model.add(1)) - log_evidence(model)))


def exact_predictive_direct(model):
    """p(y* = 1 | D) = int sigmoid(theta) p(theta | D) dtheta (check of the above)."""
    t = theta_grid(model)
    post = exact_posterior(model, t)
    return float(np.trapezoid(expit(t) * post, t))


def exact_moments(model):
    t = theta_grid(model)
    post = exact_posterior(model, t)
    m = np.trapezoid(t * post, t)
    v = np.trapezoid((t - m) ** 2 * post, t)
    return float(m), float(np.sqrt(v))


# ============================================================================ MAP and plug-in
def map_newton(model, t0=0.0, tol=1e-12, max_iter=100):
    """MAP by Newton's method. L is strictly convex (L'' >= 1/s^2 > 0), so Newton
    converges from any start; a step is halved if it does not decrease L.
    Returns (theta_hat, J) with J = L''(theta_hat), the posterior precision of Laplace."""
    t = float(t0)
    for _ in range(max_iter):
        step = model.grad(t) / model.hess(t)
        while model.neg_log_joint(t - step) > model.neg_log_joint(t) and abs(step) > 1e-15:
            step /= 2
        t -= step
        if abs(step) < tol:
            break
    else:
        raise RuntimeError("Newton did not converge")
    return t, float(model.hess(t))


def plugin(model):
    """p(y* = 1 | theta_hat) = sigmoid(theta_hat): no parameter uncertainty."""
    t_hat, _ = map_newton(model)
    return float(expit(t_hat))


# ============================================================================ Laplace
def gauss_hermite(n=80):
    """Nodes and weights for E[g(Z)], Z ~ N(0, 1) (probabilists' Hermite)."""
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z, w / np.sqrt(2 * np.pi)


def laplace(model):
    """Laplace approximation N(theta_hat, 1/J) (MacKay, 1992; Bishop, 2006, Sec. 4.4).
    Returns mean, sd, and log Z_Laplace = log p(D, theta_hat) + 1/2 log 2pi - 1/2 log J."""
    t_hat, J = map_newton(model)
    log_z = float(model.log_joint(t_hat) + 0.5 * LOG_2PI - 0.5 * np.log(J))
    return t_hat, 1 / np.sqrt(J), log_z


def laplace_predictive(model):
    """int sigmoid(theta) N(theta; theta_hat, 1/J) dtheta, by Gauss-Hermite quadrature.
    The model output is theta itself, so this is also the linearised-Laplace (GLM)
    predictive of Immer et al. (2021): the linearisation is exact."""
    m, sd, _ = laplace(model)
    z, w = gauss_hermite()
    return float(w @ expit(m + sd * z))


def laplace_probit(model):
    """MacKay's probit approximation of the same integral (Bishop, 2006, eq. 4.153):
    sigmoid(kappa * theta_hat), kappa = (1 + pi sd^2 / 8)^(-1/2)."""
    m, sd, _ = laplace(model)
    return float(expit(m / np.sqrt(1 + np.pi * sd ** 2 / 8)))


# ============================================================================ variational inference
def vi_gaussian(model, n_nodes=80):
    """Gaussian VI: q(theta) = N(m, v) maximising the ELBO (Blei et al., 2017)
        ELBO(m, v) = E_q[log p(D, theta)] + 1/2 log(2 pi e v).
    The expectation is computed by Gauss-Hermite quadrature, so the ELBO and its gradient
    (reparameterisation theta = m + sd z) are deterministic; it is optimised with BFGS over
    (m, log sd), starting from Laplace. With one parameter, mean-field and full-covariance
    Gaussian VI are the same. Returns m, sd, ELBO."""
    z, w = gauss_hermite(n_nodes)

    def neg_elbo_and_grad(par):
        m, log_sd = par
        sd = np.exp(log_sd)
        t = m + sd * z
        val = -(w @ model.log_joint(t) + 0.5 * (LOG_2PI + 1) + log_sd)
        g = model.grad(t)                    # = -d log p(D, theta) / d theta
        return val, np.array([w @ g, (w @ (g * z)) * sd - 1.0])

    m0, sd0, _ = laplace(model)
    res = minimize(neg_elbo_and_grad, x0=[m0, np.log(sd0)], jac=True, method="BFGS",
                   options={"gtol": 1e-10})
    # judge convergence by the gradient itself, relative to the posterior precision (the
    # gradient's scale grows with n): this bounds the error in m at about 1e-7 Laplace sds
    _, J = map_newton(model)
    if np.linalg.norm(res.jac) > 1e-7 * max(1.0, J):
        raise RuntimeError(f"VI optimisation failed: {res.message}, |grad| = {np.linalg.norm(res.jac):.1e}")
    return float(res.x[0]), float(np.exp(res.x[1])), float(-res.fun)


def vi_predictive(model):
    m, sd, _ = vi_gaussian(model)
    z, w = gauss_hermite()
    return float(w @ expit(m + sd * z))


# ============================================================================ HMC
def hmc(model, n_samples=5000, n_burn=1000, n_chains=4, step_size=None, n_leapfrog=10,
        seed=0):
    """Hamiltonian Monte Carlo (Neal, 2011) with unit mass, U(theta) = L(theta).

    Each iteration draws a momentum, takes a random number of leapfrog steps in
    [n_leapfrog/2, n_leapfrog] (to avoid periodic trajectories, Neal 2011, Sec. 5.4.2.2)
    and accepts with probability min(1, exp(H_old - H_new)). Chains start from
    overdispersed points (MAP +- 3 prior sds) so that the split R-hat is meaningful.
    The default step size is 0.3 times the Laplace sd (our choice).

    Returns samples (n_chains, n_samples), the acceptance rate and the split R-hat."""
    rng = np.random.default_rng(seed)
    t_hat, J = map_newton(model)
    eps = 0.3 / np.sqrt(J) if step_size is None else step_size
    starts = t_hat + model.prior_sd * np.linspace(-3, 3, n_chains)
    out = np.empty((n_chains, n_samples))
    accepted = 0
    for c in range(n_chains):
        t = starts[c]
        for i in range(n_burn + n_samples):
            p0 = rng.standard_normal()
            t_new, p = t, p0
            n_steps = rng.integers(max(1, n_leapfrog // 2), n_leapfrog + 1)
            p -= 0.5 * eps * model.grad(t_new)
            for k in range(n_steps):
                t_new += eps * p
                if k < n_steps - 1:
                    p -= eps * model.grad(t_new)
            p -= 0.5 * eps * model.grad(t_new)
            log_r = (model.neg_log_joint(t) + 0.5 * p0 ** 2) - (model.neg_log_joint(t_new) + 0.5 * p ** 2)
            if np.log(rng.uniform()) < log_r:
                t = t_new
                accepted += i >= n_burn
            if i >= n_burn:
                out[c, i - n_burn] = t
    return out, accepted / (n_chains * n_samples), split_rhat(out)


def split_rhat(chains):
    """Split R-hat (Gelman et al., 2013, Bayesian Data Analysis, Sec. 11.4)."""
    half = chains.shape[1] // 2
    s = np.concatenate([chains[:, :half], chains[:, half:2 * half]])
    m, n = s.shape
    B = n * s.mean(1).var(ddof=1)
    W = s.var(1, ddof=1).mean()
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def hmc_predictive(samples):
    return float(expit(samples).mean())


# ============================================================================ SSLA / ASSLA
def ssla_terms(model, y):
    """Unnormalised log p_SSLA(y* = y | D) (Rodemann et al., eq. 12), split into
        fit:       log p(D, y, theta_tilde) - log p(D, theta_hat)
                   (likelihood and prior increments: the refit on the pseudo-observation)
        curvature: -1/2 (log J_tilde(theta_tilde) - log J(theta_hat))
    Their sum is the log of the ratio of the two Laplace evidences."""
    t_hat, J = map_newton(model)
    aug = model.add(y)
    t_tilde, J_tilde = map_newton(aug, t0=t_hat)
    fit = float(aug.log_joint(t_tilde) - model.log_joint(t_hat))
    curv = float(-0.5 * (np.log(J_tilde) - np.log(J)))
    return {"theta_tilde": t_tilde, "fit": fit, "curvature": curv, "total": fit + curv}


def assla_terms(model, y):
    """Unnormalised log p_ASSLA(y* = y | D) (Rodemann et al., eq. 15, Algorithm 2):
    everything evaluated at the original MAP theta_hat, no refit.
        fit:       log p(y | theta_hat)
        curvature: -1/2 (log(J + J_new) - log J),  J_new = p_hat (1 - p_hat)
    J_new is the curvature of the pseudo-observation's negative log-likelihood at
    theta_hat. It does not depend on y, so the curvature term is the same for y = 0 and
    y = 1 and cancels when normalising: ASSLA equals the plug-in predictive exactly."""
    t_hat, J = map_newton(model)
    p_hat = expit(t_hat)
    fit = float(log_expit(t_hat) if y == 1 else log_expit(-t_hat))
    curv = float(-0.5 * (np.log(J + p_hat * (1 - p_hat)) - np.log(J)))
    return {"fit": fit, "curvature": curv, "total": fit + curv}


def _normalise(log_p0, log_p1):
    """p(y* = 1) from unnormalised log-probabilities of y* = 0 and 1."""
    return float(np.exp(log_p1 - np.logaddexp(log_p0, log_p1)))


def ssla(model):
    return _normalise(ssla_terms(model, 0)["total"], ssla_terms(model, 1)["total"])


def assla(model):
    return _normalise(assla_terms(model, 0)["total"], assla_terms(model, 1)["total"])


# ============================================================================ all methods
METHODS = {
    "exact": exact_predictive,
    "plug-in": plugin,
    "Laplace": laplace_predictive,
    "Laplace (probit)": laplace_probit,
    "VI": vi_predictive,
    "SSLA": ssla,
    "ASSLA": assla,
}


def all_predictives(model, with_hmc=True, seed=0):
    """p(y* = 1 | D) for every method, as a dict."""
    out = {name: f(model) for name, f in METHODS.items()}
    if with_hmc:
        s, acc, rhat = hmc(model, seed=seed)
        out["HMC"] = hmc_predictive(s)
        out["HMC acceptance"] = acc
        out["HMC split R-hat"] = rhat
    return out
