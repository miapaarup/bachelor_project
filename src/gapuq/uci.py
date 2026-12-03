"""UCI regression data, gap splits and MAP training, following Foong et al. (2019).

Data: the standard UCI regression benchmark files of Hernández-Lobato & Adams (2015), as
distributed in github.com/yaringal/DropoutUncertaintyExps (folder UCI_Datasets): per data
set a whitespace-separated data.txt, with index_features.txt and index_target.txt giving
the input and target columns.

Gap splits (Foong et al., 2019, Sec. 4): for each input dimension d, sort the data points
by x_d and use the middle 1/3 as the test set, the outer 2/3 as the training set. A data
set with D inputs gives D splits. (Ties in x_d are broken by the original order of the
data: a stable sort. How Foong et al. broke ties is not stated.)

Preprocessing (Foong et al., App. D): inputs and targets standardised to zero mean and unit
variance, with the training set's mean and sd.

MAP training (Foong et al., App. D, "MAP and Laplace"):
    one hidden layer of 50 tanh units
    prior N(0, omega^2) on every parameter
    noise variance: log sigma^2 initialised to -1, learned by maximum likelihood together
        with the weights
    Adam, minibatches of 100 drawn from the training set with replacement
    grid search on a validation set of 10% of the training set over
        omega in {1, 2}, learning rate in {0.01, 0.001}, epochs in {40, 100, 200, 400}
    then retrained with the best setting on the whole training set (incl. validation)
Selection criterion: the validation log-likelihood of the linearised Laplace predictive
    (select="laplace", default). Foong et al. tune every method on its own validation
    log-likelihood; their Laplace results therefore use exactly this criterion. All our
    methods are Laplace approximations around this one network, so they share it.
    select="plugin" (the MAP network's own validation log-likelihood) is kept as an
    alternative; with it, linearised Laplace came out clearly worse than Foong et al.'s.
Our choice (not stated by Foong et al.): one "epoch" is ceil(N / 100) minibatches.
"""
import math
import os

import numpy as np
import torch
from scipy.stats import norm

from .mlp import MLP

# folder names in UCI_Datasets of DropoutUncertaintyExps; the first one found is used
FOLDERS = {
    "boston": ["bostonHousing", "boston"],
    "concrete": ["concrete"],
    "energy": ["energy"],
    "wine": ["wine-quality-red", "wine"],
    "yacht": ["yacht"],
    "kin8nm": ["kin8nm"],
    "naval": ["naval-propulsion-plant", "naval"],
    "power": ["power-plant", "power"],
    "protein": ["protein-tertiary-structure", "protein"],
}
SMALL = ("boston", "concrete", "energy", "wine", "yacht")   # Foong et al.'s smaller data sets

GRID = {"omega": (1.0, 2.0), "lr": (0.01, 0.001), "epochs": (40, 100, 200, 400)}
BATCH_SIZE = 100
LOG_NOISE_VAR_INIT = -1.0


# ---------------------------------------------------------------------------- data
def load(name, data_dir):
    """X (n, D), y (n,) of one data set, unstandardised."""
    if name not in FOLDERS:
        raise ValueError(f"unknown data set {name!r}; choose from {sorted(FOLDERS)}")
    for folder in FOLDERS[name]:
        root = os.path.join(data_dir, folder)
        if os.path.isdir(root):
            break
    else:
        have = sorted(os.listdir(data_dir)) if os.path.isdir(data_dir) else "(folder not found)"
        raise FileNotFoundError(f"no folder for {name!r} in {data_dir}; it contains: {have}")
    path = None
    for dirpath, _, files in os.walk(root):
        if "data.txt" in files:
            path = dirpath
            break
    if path is None:
        raise FileNotFoundError(f"no data.txt under {root}")
    data = np.loadtxt(os.path.join(path, "data.txt"))
    fpath, tpath = os.path.join(path, "index_features.txt"), os.path.join(path, "index_target.txt")
    if os.path.exists(fpath) and os.path.exists(tpath):
        feats = np.atleast_1d(np.loadtxt(fpath)).astype(int)
        target = int(np.loadtxt(tpath))
    else:                                   # no index files: last column is the target
        feats, target = np.arange(data.shape[1] - 1), data.shape[1] - 1
    return data[:, feats], data[:, target]


def gap_split(X, dim):
    """Indices (train, test): test = the middle third of the points sorted by X[:, dim]."""
    n = len(X)
    order = np.argsort(X[:, dim], kind="stable")
    a, b = int(round(n / 3)), int(round(2 * n / 3))
    return np.sort(np.concatenate([order[:a], order[b:]])), np.sort(order[a:b])


class Standardiser:
    """Zero mean, unit variance, with the statistics of the training set."""

    def __init__(self, X, y):
        self.x_mean, self.x_sd = X.mean(0), X.std(0)
        self.x_sd[self.x_sd == 0] = 1.0           # constant input in the training set
        self.y_mean, self.y_sd = y.mean(), y.std()

    def x(self, X):
        return (X - self.x_mean) / self.x_sd

    def y(self, y):
        return (y - self.y_mean) / self.y_sd


# ---------------------------------------------------------------------------- training
def prior_var(net, omega):
    """N(0, omega^2) on every parameter (Foong et al., App. D, UCI)."""
    return torch.full((net.n_params,), float(omega) ** 2)


def train_map(net, X, y, omega, lr, epochs, seed):
    """MAP weights and maximum-likelihood noise sd. Returns (theta, noise_sd).

    Minimises the negative log posterior over theta and log sigma^2 (flat in log sigma^2),
    estimated on each minibatch B as  N/|B| sum_{n in B} [ r_n^2 / (2 sigma^2) + log(sigma^2)/2 ]
    + |theta|^2 / (2 omega^2),  which is unbiased for the full-data objective."""
    X, y = torch.as_tensor(X), torch.as_tensor(y)
    N = len(y)
    gen = torch.Generator().manual_seed(seed)
    theta = net.init_params(seed).clone().requires_grad_(True)
    log_var = torch.tensor(LOG_NOISE_VAR_INIT, dtype=theta.dtype, requires_grad=True)
    opt = torch.optim.Adam([theta, log_var], lr=lr)
    for _ in range(epochs * math.ceil(N / BATCH_SIZE)):
        idx = torch.randint(N, (BATCH_SIZE,), generator=gen)
        r = y[idx] - net.forward(theta, X[idx])
        nll = (N / BATCH_SIZE) * (0.5 * r ** 2 * torch.exp(-log_var) + 0.5 * log_var).sum()
        loss = nll + 0.5 * (theta ** 2).sum() / omega ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    if not (torch.isfinite(theta).all() and torch.isfinite(log_var)):
        raise FloatingPointError(f"MAP training produced NaN/inf (omega={omega}, lr={lr}, "
                                 f"epochs={epochs})")
    return theta.detach(), float(torch.exp(0.5 * log_var.detach()))


def validation_loglik(net, theta, noise_sd, omega, X_tr, y_tr, X_val, y_val, select):
    """Mean validation log-likelihood (standardised units) of the chosen predictive."""
    f = net.predict(theta, X_val)
    if select == "plugin":
        return float(np.mean(norm.logpdf(y_val, f, noise_sd)))
    if select == "laplace":
        from .methods import laplace
        from .train import Posterior
        post = Posterior(net, X_tr, y_tr, noise_sd, prior_var(net, omega))
        pred = laplace.predict(post, theta, torch.as_tensor(X_val))
        return float(np.mean(norm.logpdf(y_val, pred.mean, pred.sd)))
    raise ValueError(f"unknown selection criterion {select!r}")


def select_and_train(X, y, seed, select="laplace", progress=False):
    """Foong et al.'s grid search, then retraining on all of (X, y).

    Returns theta, noise_sd, the chosen setting, and the validation log-likelihood of
    every setting (standardised units)."""
    net = MLP(n_in=X.shape[1], n_hidden=50)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    n_val = int(round(0.1 * len(y)))
    val, tr = perm[:n_val], perm[n_val:]
    scores = []
    for omega in GRID["omega"]:
        for lr in GRID["lr"]:
            for epochs in GRID["epochs"]:
                theta, s = train_map(net, X[tr], y[tr], omega, lr, epochs, seed)
                ll = validation_loglik(net, theta, s, omega, X[tr], y[tr], X[val], y[val],
                                       select)
                scores.append({"omega": omega, "lr": lr, "epochs": epochs, "val_loglik": ll})
                if progress:
                    print(f"    omega {omega:g}, lr {lr:g}, epochs {epochs:>3}: "
                          f"validation log-lik {ll:.3f}", flush=True)
    best = max(scores, key=lambda d: d["val_loglik"] if np.isfinite(d["val_loglik"]) else -np.inf)
    theta, s = train_map(net, X, y, best["omega"], best["lr"], best["epochs"], seed)
    return net, theta, s, best, scores
