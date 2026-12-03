"""Evaluation against the known truth of a toy problem.

At each test input x, the true distribution of y is N(f_true(x), sigma^2). Because it is
known, coverage and NLL are computed exactly (as expectations over y), instead of by
counting a finite set of noisy test points.
"""
import numpy as np
from scipy.stats import norm

from .predictive import GaussianPredictive

LEVELS = (0.50, 0.75, 0.90, 0.95)


def score(pred, true_mean, true_sd, levels=LEVELS):
    """Per test input: expected coverage of the central intervals, expected NLL, the
    predictive sd and the error of the predictive mean."""
    out = {}
    for lv in levels:
        lo, hi = pred.interval(lv)
        out[f"cov{int(lv * 100)}"] = norm.cdf((hi - true_mean) / true_sd) - norm.cdf((lo - true_mean) / true_sd)
    if isinstance(pred, GaussianPredictive):
        # E_y[-log N(y; m, v)] with y ~ N(true_mean, true_sd^2), in closed form
        out["nll"] = 0.5 * np.log(2 * np.pi * pred.var) + \
            (true_sd ** 2 + (true_mean - pred.mean) ** 2) / (2 * pred.var)
    else:
        out["nll"] = pred.expected_nll(true_mean, true_sd)
    # held-out log-likelihood (Foong et al., 2019): the same quantity with the sign
    # flipped, so that higher is better
    out["loglik"] = -out["nll"]
    out["sd"] = pred.sd
    out["abs_err"] = np.abs(pred.mean - true_mean)
    return out


def score_observed(pred, y, levels=LEVELS):
    """Per test point, for real data where only the observed y is known (UCI): whether y
    lies in each central interval (its mean over the test set is the empirical coverage,
    as in Rodemann et al., Table 4), the log predictive density at y (held-out
    log-likelihood, Foong et al., 2019), the predictive sd and the squared error."""
    out = {}
    for lv in levels:
        lo, hi = pred.interval(lv)
        out[f"cov{int(lv * 100)}"] = ((lo <= y) & (y <= hi)).astype(float)
    if isinstance(pred, GaussianPredictive):
        out["loglik"] = norm.logpdf(y, pred.mean, pred.sd)
    else:
        out["loglik"] = pred.logpdf_at(y[:, None])[:, 0]
    out["sd"] = pred.sd
    out["sq_err"] = (pred.mean - y) ** 2
    return out


def summarise_by_region(per_seed, labels, regions=("data", "between", "outside")):
    """per_seed: list over seeds of {metric: array over test inputs}.
    Returns {region: {metric: (mean over seeds, sd over seeds)}}; each seed's value is
    first averaged over the test inputs in that region."""
    out = {}
    for r in regions:
        mask = labels == r
        out[r] = {k: (float(np.mean([np.mean(s[k][mask]) for s in per_seed])),
                      float(np.std([np.mean(s[k][mask]) for s in per_seed])))
                  for k in per_seed[0]}
    return out
