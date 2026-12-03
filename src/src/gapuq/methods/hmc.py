"""HMC reference: samples from the posterior p(theta | D) ∝ exp(-L(theta)) itself, the same
posterior that all other methods approximate (same network, likelihood and prior).

Sampler: plain Hamiltonian Monte Carlo (Neal, 2011, "MCMC using Hamiltonian dynamics"),
run with the hamiltorch library (Cobb et al., 2019).

Settings from Foong et al. (2019), Appendix D:
    step size drawn uniformly from [0.001, 0.0015] for every iteration
    number of leapfrog steps drawn uniformly from {5, ..., 10} for every iteration
    10,000 burn-in iterations, then 20,000 iterations kept
hamiltorch uses one fixed step size and number of leapfrog steps per call, so to draw them
anew every iteration as Foong et al. do, hamiltorch is called for one iteration at a time.

Mass matrix: identity by default (Foong et al.). With mass="laplace", a diagonal mass
matrix whose inverse is the Laplace posterior variances diag(GGN^-1) at theta_hat; Neal
(2011, Sec. 4.1) recommends a mass matrix approximating the inverse posterior covariance,
so that one step size suits both stiff and flat directions. It changes only how
efficiently the chain explores, not the distribution it samples.

Our choices (not specified by Foong et al.):
    chains start at the MAP weights theta_hat;
    n_chains independent chains (different random seeds), as a convergence check: the
        split R-hat of the network output f(x) at every test input is reported
        (Gelman et al., 2013, Bayesian Data Analysis, Sec. 11.4); values near 1 mean the
        chains agree;
    every thin-th kept iteration is used for the predictive (Foong et al. used 100
        samples for their error bars; we use more, since we evaluate densities).

Predictive: the average over the samples of the likelihood,
    p(y | x, D) ≈ (1/S) sum_s N(y; f(x; theta_s), sigma^2),
a mixture of Gaussians. It is evaluated on a fine grid of y per test input, so coverage and
log-likelihood are computed from the mixture itself.
"""
import contextlib
import io

import numpy as np
import torch
from scipy.special import logsumexp

from .. import linalg
from ..predictive import GridPredictive

NAME = "HMC"


def _silence_progress_bar(hamiltorch):
    """hamiltorch updates a progress bar after every call and divides by the elapsed time,
    which is measured as 0 for a single quick iteration on Windows (ZeroDivisionError).
    The progress bar is cosmetic only, so we replace its functions by no-ops."""
    util = hamiltorch.util
    for name in ("progress_bar_init", "progress_bar_update", "progress_bar_end"):
        if hasattr(util, name):
            setattr(util, name, lambda *args, **kwargs: None)


def run_chain(post, theta_init, seed, n_burn=10_000, n_keep=20_000, thin=20,
              step_range=(0.001, 0.0015), leapfrog_range=(5, 10), inv_mass=None,
              progress=False):
    """One chain. Returns the kept samples (n_keep // thin, P) and the acceptance rate."""
    import hamiltorch
    _silence_progress_bar(hamiltorch)
    hamiltorch.set_random_seed(seed)
    rng = np.random.default_rng(seed)

    def log_prob(theta):
        return -post.loss(theta)

    theta = theta_init.detach().clone()
    kept, n_accepted = [], 0
    for it in range(n_burn + n_keep):
        step = rng.uniform(*step_range)
        n_leapfrog = int(rng.integers(leapfrog_range[0], leapfrog_range[1] + 1))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            # (hamiltorch prints a progress line per call)
            out = hamiltorch.sample(log_prob_func=log_prob, params_init=theta,
                                    num_samples=2, step_size=step,
                                    num_steps_per_sample=n_leapfrog,
                                    inv_mass=inv_mass, sampler=hamiltorch.Sampler.HMC)
        new = out[-1].detach()              # out = [start, state after one iteration]
        n_accepted += int(not torch.equal(new, theta))
        theta = new
        if it >= n_burn and (it - n_burn) % thin == 0:
            kept.append(theta.clone())
        if progress and (it + 1) % 5000 == 0:
            print(f"  HMC chain (seed {seed}): {it + 1}/{n_burn + n_keep} iterations", flush=True)
    return torch.stack(kept), n_accepted / (n_burn + n_keep)


def split_rhat(draws):
    """Split R-hat per column. draws: (chains, n, X) -> (X,)."""
    C, n, _ = draws.shape
    half = n // 2
    chains = np.concatenate([draws[:, :half], draws[:, half:2 * half]], axis=0)   # (2C, half, X)
    W = chains.var(axis=1, ddof=1).mean(axis=0)
    B = half * chains.mean(axis=1).var(axis=0, ddof=1)
    var_hat = (half - 1) / half * W + B / half
    with np.errstate(divide="ignore", invalid="ignore"):
        rhat = np.sqrt(var_hat / W)
    return np.where(W > 0, rhat, np.inf)        # chains that never moved: not converged


MASSES = ("identity", "laplace", "jacobi")


def inverse_mass(post, theta, mass):
    """Diagonal inverse mass matrix (or None for the identity).

    identity  Foong et al.
    laplace   the Laplace posterior variances, diag(GGN^-1) at theta_hat (Neal, 2011, Sec. 4.1)
    jacobi    1 / diag(GGN) at theta_hat: the standard diagonal ("Jacobi") preconditioner.
              With strongly correlated parameters the marginal variances of "laplace" can be
              far larger than the narrowest directions, which this choice avoids.
    """
    if mass == "identity":
        return None
    G = post.ggn(theta).detach()
    if mass == "laplace":
        return torch.diagonal(linalg.inverse(G, "HMC mass matrix: GGN at the MAP"))
    if mass == "jacobi":
        return 1 / torch.diagonal(G)
    raise ValueError(mass)


def stability_limit(post, theta, mass):
    """Largest stable leapfrog step size for the Gaussian approximation N(theta_hat, GGN^-1)
    of the posterior: 2 / sqrt(lambda_max(M^-1 GGN)) (cf. Neal, 2011, Sec. 4.2: the leapfrog
    method is stable for a Gaussian only if the step is below twice its narrowest sd, in
    the coordinates set by the mass matrix). Larger steps make almost every proposal be
    rejected; a step of about a third to a half of this limit is a reasonable start."""
    G = post.ggn(theta).detach()
    m = inverse_mass(post, theta, mass)
    if m is not None:
        d = torch.sqrt(m)
        G = d[:, None] * G * d[None, :]
    lam_max = torch.linalg.eigvalsh(G)[-1]
    return float(2 / torch.sqrt(lam_max))


def predict(post, theta, X_test, n_chains=2, seed=0, n_grid=2001, progress=False,
            mass="identity", **chain_kw):
    sigma = post.noise_sd
    chain_kw["inv_mass"] = inverse_mass(post, theta, mass)
    samples, acc = [], []
    for c in range(n_chains):
        s, a = run_chain(post, theta, seed=1000 * seed + c, progress=progress, **chain_kw)
        samples.append(s)
        acc.append(a)
    with torch.no_grad():
        f = np.stack([post.net.forward(s, X_test).numpy() for s in samples])     # (chains, n, X)
    rhat = split_rhat(f)
    f_all = f.reshape(-1, f.shape[-1])                                            # (S, X)

    ygrid = np.empty((f_all.shape[1], n_grid))
    logp = np.empty_like(ygrid)
    for i in range(f_all.shape[1]):
        ygrid[i] = np.linspace(f_all[:, i].min() - 6 * sigma, f_all[:, i].max() + 6 * sigma, n_grid)
        comp = -0.5 * ((ygrid[i][None, :] - f_all[:, i][:, None]) / sigma) ** 2
        logp[i] = logsumexp(comp, axis=0)                  # normalised by GridPredictive
    pred = GridPredictive(ygrid=ygrid, logp=logp,
                          info={"acceptance": float(np.mean(acc)), "rhat_max": float(rhat.max()),
                                "stability_limit": stability_limit(post, theta, mass),
                                "n_samples": int(f_all.shape[0])})
    pred.epistemic_sd = f_all.std(axis=0)                  # spread of f(x) over the samples
    return pred
