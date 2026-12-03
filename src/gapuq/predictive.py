"""Containers for predictive distributions p(y | x, data) over a set of test inputs.

Every method returns one of these, so evaluation and plotting work the same for all:
    .mean, .sd           arrays over the test inputs
    .interval(level)     central interval (lower, upper) at the given level
    .epistemic_sd        sd of the function f(x) without noise, if the method defines one

GaussianPredictive: plug-in and linearised Laplace (closed form).
GridPredictive:     ASSLA and SSLA, which give a log-density at chosen y-values. It is
                    normalised on a fine grid of y-values per test input, and all summaries
                    are computed from that grid directly (no kernel density estimate).
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.stats import norm


@dataclass
class GaussianPredictive:
    mean: np.ndarray
    var: np.ndarray
    epistemic_var: Optional[np.ndarray] = None

    @property
    def sd(self):
        return np.sqrt(self.var)

    @property
    def epistemic_sd(self):
        return None if self.epistemic_var is None else np.sqrt(self.epistemic_var)

    def interval(self, level):
        z = norm.ppf(0.5 + level / 2)
        return self.mean - z * self.sd, self.mean + z * self.sd


def _trapezoid_weights(y):
    """Trapezoid-rule weights for a sorted grid y (last axis)."""
    w = np.zeros_like(y)
    d = np.diff(y, axis=-1)
    w[..., :-1] += d / 2
    w[..., 1:] += d / 2
    return w


@dataclass
class GridPredictive:
    """Densities on a grid. ygrid and logp have shape (n_test, n_grid); each row is one
    test input with its own sorted y-grid. logp may be -inf where the method assigns no
    density (e.g. where its curvature stops being positive definite)."""
    ygrid: np.ndarray
    logp: np.ndarray
    info: dict = field(default_factory=dict)
    epistemic_sd = None

    def __post_init__(self):
        w = _trapezoid_weights(self.ygrid)
        m = np.max(self.logp, axis=1, keepdims=True)
        dens = np.exp(self.logp - m) * (self.logp > -np.inf)
        Z = np.sum(dens * w, axis=1, keepdims=True)
        self.logp = np.where(self.logp > -np.inf, self.logp - m - np.log(Z), -np.inf)
        self._mass = dens * w / Z                      # probability per grid point
        self.mean = np.sum(self._mass * self.ygrid, axis=1)
        self.var = np.sum(self._mass * (self.ygrid - self.mean[:, None]) ** 2, axis=1)
        self.sd = np.sqrt(self.var)
        # how much probability sits in the outermost 1% of the grid on each side:
        # should be ~0, otherwise the grid is too narrow
        k = max(1, self.ygrid.shape[1] // 100)
        self.edge_mass = self._mass[:, :k].sum(1) + self._mass[:, -k:].sum(1)

    def interval(self, level):
        cdf = np.cumsum(self._mass, axis=1) - self._mass / 2
        a = (1 - level) / 2
        lo = np.array([np.interp(a, c, y) for c, y in zip(cdf, self.ygrid)])
        hi = np.array([np.interp(1 - a, c, y) for c, y in zip(cdf, self.ygrid)])
        return lo, hi

    def logpdf_at(self, y):
        """Normalised log-density at points y (shape (n_test, k)), by linear interpolation.
        Beyond the ends of the grid it is extrapolated linearly from the last two grid
        points (the tails of a smooth density). Where the method itself assigned zero
        density (-inf), it stays zero: no interpolation into or across such points."""
        out = np.full(y.shape, -np.inf)
        for i, (yg, lp) in enumerate(zip(self.ygrid, self.logp)):
            ok = lp > -np.inf
            if ok.sum() < 2:
                continue
            idx = np.where(ok)[0]
            if np.any(np.diff(idx) > 1):
                raise ValueError("density with zero-density holes inside its support")
            a, b = idx[0], idx[-1]
            ygv, lpv = yg[a:b + 1], lp[a:b + 1]
            yi = y[i]
            inside = (yi >= ygv[0]) & (yi <= ygv[-1])
            out[i, inside] = np.interp(yi[inside], ygv, lpv)
            if a == 0:                    # grid starts inside the support: extrapolate the tail
                m = yi < ygv[0]
                out[i, m] = lpv[0] + (yi[m] - ygv[0]) * (lpv[1] - lpv[0]) / (ygv[1] - ygv[0])
            if b == len(lp) - 1:
                m = yi > ygv[-1]
                out[i, m] = lpv[-1] + (yi[m] - ygv[-1]) * (lpv[-1] - lpv[-2]) / (ygv[-1] - ygv[-2])
        return out

    def expected_nll(self, true_mean, true_sd, n_nodes=60):
        """E_y[-log p(y)] with y ~ N(true_mean, true_sd^2), by Gauss-Hermite quadrature."""
        nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
        yq = true_mean[:, None] + true_sd * nodes[None, :]
        return -(self.logpdf_at(yq) @ weights) / np.sqrt(2 * np.pi)
