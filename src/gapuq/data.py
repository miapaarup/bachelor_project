"""Toy regression problems with gaps in the input data.

The default problem follows the setup of Foong et al. (2019), "'In-Between' Uncertainty
in Bayesian Neural Networks": a sine wave with homoscedastic Gaussian noise, observed in
two separated clusters of inputs. Foong et al. do not state the exact function, cluster
positions or number of points; the values below are our own choices.

Every test input is assigned to one of three regions:
    "data"     inside one of the training clusters
    "between"  between two clusters (the gap)
    "outside"  beyond the outermost clusters
"""
from dataclasses import dataclass, field
from typing import Callable, Tuple

import numpy as np

REGIONS = ("data", "between", "outside")


@dataclass(frozen=True)
class ToyProblem:
    name: str
    f: Callable[[np.ndarray], np.ndarray]          # true function
    clusters: Tuple[Tuple[float, float], ...]      # input intervals with training data
    n_per_cluster: int
    noise_sd: float                                # homoscedastic, known
    x_range: Tuple[float, float]                   # range on which we evaluate
    description: str = field(default="", compare=False)

    # ---------------------------------------------------------------- data
    def sample_train(self, seed: int):
        """Training inputs uniform within each cluster, outputs f(x) + noise.
        Returns X of shape (N, 1) and y of shape (N,)."""
        rng = np.random.default_rng(seed)
        x = np.concatenate([rng.uniform(a, b, self.n_per_cluster) for a, b in self.clusters])
        y = self.f(x) + self.noise_sd * rng.standard_normal(x.shape)
        return x[:, None], y

    def eval_grid(self, n: int = 401):
        """Evenly spaced test inputs over x_range, shape (n, 1)."""
        return np.linspace(*self.x_range, n)[:, None]

    # ---------------------------------------------------------------- regions
    def region_of(self, x: np.ndarray) -> np.ndarray:
        """Label each input as 'data', 'between' or 'outside'."""
        x = np.asarray(x).reshape(-1)
        lo = min(a for a, _ in self.clusters)
        hi = max(b for _, b in self.clusters)
        in_data = np.zeros(x.shape, bool)
        for a, b in self.clusters:
            in_data |= (x >= a) & (x <= b)
        labels = np.full(x.shape, "between", dtype=object)
        labels[in_data] = "data"
        labels[(x < lo) | (x > hi)] = "outside"
        return labels


SINE_TWO_CLUSTERS = ToyProblem(
    name="sine_two_clusters",
    f=lambda x: np.sin(3 * x),
    clusters=((-1.0, -0.5), (0.5, 1.0)),
    n_per_cluster=50,
    noise_sd=0.1,
    x_range=(-2.0, 2.0),
    description="sin(3x) + N(0, 0.1^2), inputs uniform on [-1,-0.5] and [0.5,1], "
                "50 points each (setup in the style of Foong et al., 2019)",
)

SINE_WIDE_GAP = ToyProblem(
    name="sine_wide_gap",
    f=lambda x: np.sin(3 * x),
    clusters=((-1.5, -1.0), (1.0, 1.5)),
    n_per_cluster=50,
    noise_sd=0.1,
    x_range=(-2.0, 2.0),
    description="sin(3x) + N(0, 0.1^2), inputs uniform on [-1.5,-1] and [1,1.5], "
                "50 points each (gap of 2, read off Fig. 1 of Foong et al., 2019)",
)

PROBLEMS = {p.name: p for p in [SINE_TWO_CLUSTERS, SINE_WIDE_GAP]}
