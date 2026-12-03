"""From log-densities at candidate values to a predictive distribution.

ASSLA and SSLA only give an unnormalised log-density log p(y | x, D) at the values of y
where they are evaluated (the candidates). Two steps turn these into a predictive
distribution:

1. Candidates. As in the authors' code (NeighborhoodSampling in their
   SamplingStrategy.py): for each test input,
       y_k = y_hat(x) + c_k,   k = 1..n,
   with offsets c_k evenly spaced on [-scale * s_y, +scale * s_y]; s_y is the standard
   deviation of the training targets (population sd, as torch's unbiased=False).
   The authors use n = 20 and scale = 1.96 (Appendix C of the paper also states n = 20).

2. Density. Two options:
   "grid" (default, ours; as in Experiment 1 of the thesis): the candidates are used as a
          grid. The density is normalised over the grid (trapezoidal rule) and the mean,
          sd, intervals and NLL are read from it directly. This needs enough candidates
          over a wide enough range; the edge weight (below) checks the range.
   "kde"  (the authors' code): a weighted Gaussian kernel density estimate
          (scipy.stats.gaussian_kde, default Scott bandwidth) with weights
          w_k ∝ exp(log p(y_k)). The kernel adds its own width to the distribution.
          Their code reports the kernel bandwidth as the predictive sd; we instead compute
          all summaries from the KDE density itself.

Both return a GridPredictive. Its .info holds the edge weight per test input: the
probability on the two outermost candidates. If it is not small, the candidate range
cuts off the distribution.
"""
import numpy as np
from scipy.special import softmax
from scipy.stats import gaussian_kde

from .predictive import GridPredictive

# Defaults for the grid: a wider range and more points than the authors' 20 over +-1.96 s_y,
# so that the edges carry no weight and the grid resolves a distribution as narrow as the
# noise (sigma = 0.1): checked in tests/test_methods.py (interval width within 1%).
GRID_N = 301
GRID_SCALE = 5.0


def neighborhood_candidates(y_hat, y_train, n=20, scale=1.96):
    """Candidate values, shape (n_test, n): y_hat + linspace(-scale*s_y, scale*s_y, n)."""
    s_y = np.std(y_train)                         # population sd, as torch unbiased=False
    offsets = np.linspace(-scale * s_y, scale * s_y, n)
    return np.asarray(y_hat)[:, None] + offsets[None, :]


def to_predictive(cands, logp, density="grid"):
    if density == "grid":
        return grid_predictive(cands, logp)
    if density == "kde":
        return kde_predictive(cands, logp)
    raise ValueError(f"unknown density {density!r}")


def grid_predictive(cands, logp):
    """Normalise the log-density over the candidates, used as a grid."""
    p = GridPredictive(ygrid=cands, logp=logp)
    p.info = {"edge_weight": p._mass[:, 0] + p._mass[:, -1]}
    return p


def kde_predictive(cands, logp, n_grid=2001, pad=6.0):
    """Weighted Gaussian KDE per test input, evaluated on a fine grid of y-values.

    cands, logp: shape (n_test, n). The grid covers the candidates plus pad bandwidths on
    each side. .info also holds the KDE bandwidth and the sd of the weighted candidates."""
    n_test = cands.shape[0]
    ygrid = np.empty((n_test, n_grid))
    logpdf = np.empty((n_test, n_grid))
    bw, wsd, edge = np.empty(n_test), np.empty(n_test), np.empty(n_test)
    for i in range(n_test):
        w = softmax(logp[i])
        m = np.sum(w * cands[i])
        wsd[i] = np.sqrt(np.sum(w * (cands[i] - m) ** 2))
        edge[i] = w[0] + w[-1]
        try:
            kde = gaussian_kde(cands[i], weights=w)
        except np.linalg.LinAlgError as err:
            raise ValueError(f"KDE failed at test input {i}: (almost) all weight on one "
                             "candidate; the candidate spacing is too coarse") from err
        bw[i] = np.sqrt(kde.covariance[0, 0])
        ygrid[i] = np.linspace(cands[i, 0] - pad * bw[i], cands[i, -1] + pad * bw[i], n_grid)
        logpdf[i] = kde.logpdf(ygrid[i])
    return GridPredictive(ygrid=ygrid, logp=logpdf,
                          info={"bandwidth": bw, "candidate_sd": wsd, "edge_weight": edge})
