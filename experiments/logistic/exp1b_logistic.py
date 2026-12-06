r"""
Experiment 1b: Bayesian logistic regression.

Mirrors Experiment 1a (Bayesian linear regression) for classification.

Model:   y ~ Bernoulli(sigmoid(a + b x)),   theta = (a, b) ~ N(0, 3^2 I)
Data:    x ~ U(-2, 2), true a = 0.5, b = 2;  n in {10, 30, 100}; 200 data sets each
Test:    61 inputs in [-6, 6]; "inside" |x| <= 2, "outside" |x| > 2

Methods (all built on the same MAP fit and curvature, prior included):
  exact     2D grid quadrature of the posterior predictive
  plug-in   sigmoid(theta_hat^T x)
  laplace   linearised Laplace: f ~ N(theta_hat^T x, x^T H^-1 x), integrated
            against the sigmoid with Gauss-Hermite quadrature
            (Bishop 2006, Sec. 4.5; MacKay 1992)
  ssla      for y in {0, 1}: refit the MAP on D + (x*, y) (Newton), score =
            log joint at refit - 1/2 log|H_tilde| minus the same before; normalise
  assla     log p(y | x*, theta_hat) - 1/2 log|H + s(1-s) x x^T|; normalise

Metrics, averaged over test inputs in each region and over data sets:
  abs error  |p(y=1 | x*) - exact|
  exp. loglik  p_true log p + (1 - p_true) log(1 - p)   (higher is better)
"""
import numpy as np
from pathlib import Path

# results go to <repo>/results/logistic, wherever the script is run from
OUT = Path(__file__).resolve().parents[2] / "results" / "logistic"
OUT.mkdir(parents=True, exist_ok=True)

rng_master = np.random.default_rng(2026)
A_TRUE, B_TRUE, TAU = 0.5, 2.0, 3.0
NS, REPS = [10, 30, 100], 200
XT = np.linspace(-6, 6, 61)
XT_TILDE = np.stack([np.ones_like(XT), XT], 1)
INSIDE = np.abs(XT) <= 2
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(60)
GH_W = GH_W / GH_W.sum()


def sig(t):
    return 1 / (1 + np.exp(-t))


def log_sig(t):
    return -np.logaddexp(0, -t)


def log_joint(th, X, y):
    f = X @ th
    return (y * log_sig(f) + (1 - y) * log_sig(-f)).sum() - (th @ th) / (2 * TAU**2)


def hess(th, X):
    p = sig(X @ th)
    return (X * (p * (1 - p))[:, None]).T @ X + np.eye(2) / TAU**2


def map_fit(X, y, th0=None):
    th = np.zeros(2) if th0 is None else th0.copy()
    # Newton's method with backtracking line search (the log-posterior is
    # concave, so this always converges)
    for _ in range(200):
        g = X.T @ (y - sig(X @ th)) - th / TAU**2
        step = np.linalg.solve(hess(th, X), g)
        f0, t = log_joint(th, X, y), 1.0
        while log_joint(th + t * step, X, y) < f0 + 1e-4 * t * (g @ step) and t > 1e-10:
            t *= 0.5
        th = th + t * step
        if np.abs(g).max() < 1e-10:
            break
    return th


def exact_pred(X, y, th, H):
    # grid centred at the MAP, +-10 Laplace sds per axis
    sd = np.sqrt(np.diag(np.linalg.inv(H)))
    ga = np.linspace(th[0] - 10 * sd[0], th[0] + 10 * sd[0], 241)
    gb = np.linspace(th[1] - 10 * sd[1], th[1] + 10 * sd[1], 241)
    A, B = np.meshgrid(ga, gb, indexing="ij")
    F = A[..., None] * X[:, 0] + B[..., None] * X[:, 1]
    lj = (y * log_sig(F) + (1 - y) * log_sig(-F)).sum(-1) - (A**2 + B**2) / (2 * TAU**2)
    w = np.exp(lj - lj.max()); w /= w.sum()
    Ft = A[..., None] + B[..., None] * XT
    return (w[..., None] * sig(Ft)).sum((0, 1))


def run_one(n, rng):
    x = rng.uniform(-2, 2, n)
    X = np.stack([np.ones(n), x], 1)
    y = (rng.uniform(size=n) < sig(A_TRUE + B_TRUE * x)).astype(float)
    th = map_fit(X, y)
    H = hess(th, X)
    Hinv = np.linalg.inv(H)
    lj0 = log_joint(th, X, y)
    _, ld0 = np.linalg.slogdet(H)

    out = {"exact": exact_pred(X, y, th, H)}
    f = XT_TILDE @ th
    out["plugin"] = sig(f)
    v = np.einsum("ti,ij,tj->t", XT_TILDE, Hinv, XT_TILDE)
    out["laplace"] = (GH_W * sig(f[:, None] + np.sqrt(v)[:, None] * GH_X)).sum(1)

    ssla, assla = np.empty(len(XT)), np.empty(len(XT))
    for t, xt in enumerate(XT_TILDE):
        logs = {}
        for yy in (1.0, 0.0):
            Xa, ya = np.vstack([X, xt]), np.append(y, yy)
            tt = map_fit(Xa, ya, th)
            _, ld = np.linalg.slogdet(hess(tt, Xa))
            logs[yy] = log_joint(tt, Xa, ya) - lj0 - 0.5 * (ld - ld0)
        m = max(logs.values())
        ssla[t] = np.exp(logs[1.0] - m) / (np.exp(logs[1.0] - m) + np.exp(logs[0.0] - m))
        p = sig(xt @ th)
        _, ldA = np.linalg.slogdet(H + p * (1 - p) * np.outer(xt, xt))
        a1 = np.log(p) - 0.5 * (ldA - ld0)
        a0 = np.log(1 - p) - 0.5 * (ldA - ld0)
        assla[t] = 1 / (1 + np.exp(a0 - a1))
    out["ssla"], out["assla"] = ssla, assla
    return out


METHODS = ["exact", "laplace", "ssla", "assla", "plugin"]
p_true = sig(A_TRUE + B_TRUE * XT)
results, example = {}, None
for n in NS:
    acc = {m: [] for m in METHODS}
    for r in range(REPS):
        o = run_one(n, rng_master)
        if n == 10 and r == 0:
            example = o
        for m in METHODS:
            acc[m].append(o[m])
    results[n] = {m: np.array(v) for m, v in acc.items()}

np.savez(OUT / "exp1b_results.npz", **{f"{m}_n{n}": results[n][m] for n in NS for m in METHODS},
         **{f"example_{m}": example[m] for m in METHODS}, xt=XT, p_true=p_true)


def eloglik(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return p_true * np.log(p) + (1 - p_true) * np.log(1 - p)


print("n  region  | abs error vs exact (laplace ssla assla plugin) | exp. log-lik (exact laplace ssla assla plugin)")
for n in NS:
    R = results[n]
    for name, mask in [("inside", INSIDE), ("outside", ~INSIDE)]:
        err = [np.abs(R[m] - R["exact"])[:, mask].mean() for m in ["laplace", "ssla", "assla", "plugin"]]
        ll = [eloglik(R[m])[:, mask].mean() for m in METHODS]
        print(f"{n:4d} {name:8s}| " + " ".join(f"{e:.4f}" for e in err) + " | " + " ".join(f"{l:.3f}" for l in ll))
print("max |assla - plugin| over everything:",
      max(np.abs(results[n]["assla"] - results[n]["plugin"]).max() for n in NS))
print("saved", OUT / "exp1b_results.npz")
