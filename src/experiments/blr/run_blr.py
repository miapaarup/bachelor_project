"""Experiment 1: does ASSLA capture epistemic uncertainty? Bayesian linear regression.

Setup as in the thesis (from the authors' linear-regression script, with test inputs
also outside the training range):
    y = 3 + 5x + eps,  eps ~ N(0, sigma^2),  sigma = 10,  x ~ U(-5, 5)
    training set sizes n in {10, 100, 1000}, 200 data sets each
    61 test inputs evenly spaced in [-15, 15]
    prior theta ~ N(0, 10^6 I) (effectively flat)

Compared at every test input:
    exact     closed-form Bayesian predictive (gapuq/linear.py)
    SSLA      gapuq/methods/ssla.py (refit in closed form for a linear model)
    ASSLA     gapuq/methods/assla.py
    plug-in   gapuq/methods/plugin.py
ASSLA and SSLA use the same candidate rule and grid as the toy experiment
(gapuq/candidates.py): 301 candidates around y_hat, normalised on the grid. The range is
+-8 sd of the training targets here (toy: +-5), because with n = 10 the exact predictive
sd far from the data (about 22) is large compared with that sd; the edge weight printed
per n checks that the range does not cut off the distribution.

Metrics, per test input and averaged over the data sets:
    predictive sd (and its ratio to the exact sd)
    coverage of the 95% interval: probability that a new y ~ N(3 + 5x, sigma^2) falls
        inside, computed exactly (the expectation of the empirical coverage)
    expected negative log-likelihood of a new y (held-out log-likelihood, negated)

    python experiments/blr/run_blr.py                 # n = 10, 100, 1000; 200 data sets
    python experiments/blr/run_blr.py --reps 20       # quick check
    python experiments/blr/run_blr.py --plot-only     # redraw figures from saved results

Outputs in results/blr/: summary.txt / .csv, results.npz, fig1-fig4 (.png and .pdf).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from gapuq.candidates import GRID_N  # noqa: E402
from gapuq.evaluate import score  # noqa: E402
from gapuq.linear import LinearModel  # noqa: E402
from gapuq.methods import assla, plugin, ssla  # noqa: E402
from gapuq.predictive import GaussianPredictive  # noqa: E402
from gapuq.train import Posterior  # noqa: E402

METHODS = ["exact", "SSLA", "ASSLA", "plug-in"]
THETA_TRUE = np.array([3.0, 5.0])
TRAIN_RANGE = (-5.0, 5.0)


def true_mean(x):
    return THETA_TRUE[0] + THETA_TRUE[1] * x


def run_one(n, seed, args, x_test):
    """One data set: predictive distributions of all methods at all test inputs."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(*TRAIN_RANGE, n)
    y = true_mean(x) + args.sigma * rng.standard_normal(n)
    model = LinearModel(prior_variance=args.prior_var)
    post = Posterior(model, x[:, None], y, args.sigma, model.prior_var())
    theta = model.map_closed_form(post)
    X_test = x_test[:, None]

    m, v = model.exact_predictive(post, X_test)
    cand = {"n_candidates": args.n_candidates, "scale": args.candidate_scale}
    preds = {
        "exact": GaussianPredictive(mean=m, var=v),
        "SSLA": ssla.predict(post, theta, X_test, batch=4000, **cand),
        "ASSLA": assla.predict(post, theta, X_test, **cand),
        "plug-in": plugin.predict(post, theta, X_test),
    }
    curvature = assla.curvature_term(post, theta, X_test)
    return preds, curvature, (x, y, model.predict(theta, X_test))


def run(args):
    x_test = np.linspace(-args.x_max, args.x_max, 61)
    res = {"x_test": x_test, "ns": np.array(args.n)}
    for n in args.n:
        t0 = time.time()
        sd, sd_ratio, cov, nll = ({m: [] for m in METHODS} for _ in range(4))
        curv, edge = [], []
        for r in range(args.reps):
            preds, c, data = run_one(n, seed=1000 * n + r, args=args, x_test=x_test)
            curv.append(c)
            edge.append(max(preds[m].info["edge_weight"].max() for m in ("SSLA", "ASSLA")))
            for m in METHODS:
                s = score(preds[m], true_mean(x_test), args.sigma)
                sd[m].append(s["sd"])
                sd_ratio[m].append(s["sd"] / preds["exact"].sd)
                cov[m].append(s["cov95"])
                nll[m].append(s["nll"])
            if r == 0:          # one data set for the interval figure
                x, y, fit = data
                res[f"n{n}__x_train"], res[f"n{n}__y_train"], res[f"n{n}__fit"] = x, y, fit
                for m in METHODS:
                    lo, hi = preds[m].interval(0.95)
                    res[f"n{n}__{m}__lo"], res[f"n{n}__{m}__hi"] = lo, hi
        for m in METHODS:
            res[f"n{n}__{m}__sd"] = np.mean(sd[m], 0)
            res[f"n{n}__{m}__sd_ratio"] = np.mean(sd_ratio[m], 0)
            res[f"n{n}__{m}__cov95"] = np.mean(cov[m], 0)
            res[f"n{n}__{m}__nll"] = np.mean(nll[m], 0)
        res[f"n{n}__curvature"] = np.mean(curv, 0)
        print(f"n = {n}: {args.reps} data sets in {time.time() - t0:.0f}s; largest edge weight "
              f"(ASSLA/SSLA) {max(edge):.1e}", flush=True)
    return res


# ---------------------------------------------------------------------- output
# Purple/pink palette. The line styles differ too, so the methods stay distinguishable
# in greyscale and where curves lie on top of each other.
STYLE = {
    "exact": dict(color="#3C1361", lw=2.0, ls="-"),       # deep purple
    "SSLA": dict(color="#E91E63", lw=2.0, ls="--"),       # pink
    "ASSLA": dict(color="#9575CD", lw=2.2, ls=":"),       # lavender
    "plug-in": dict(color="#F48FB1", lw=1.5, ls="-."),    # light pink
}
TRAIN_SHADE = "#EDE7F6"      # light lavender
TRAIN_POINTS = "#CE93D8"     # orchid
N_STYLES = [dict(color="#6A1B9A", ls="-"), dict(color="#D81B60", ls="--"),
            dict(color="#F06292", ls=":")]                 # fig 4, one per n


def summary(res, outdir):
    x_test = res["x_test"]
    inside = (x_test >= TRAIN_RANGE[0]) & (x_test <= TRAIN_RANGE[1])
    rows = []
    for n in res["ns"]:
        for region, mask in (("inside", inside), ("outside", ~inside)):
            for m in METHODS:
                rows.append([int(n), region, m,
                             float(np.mean(res[f"n{n}__{m}__sd_ratio"][mask])),
                             float(np.mean(res[f"n{n}__{m}__cov95"][mask])),
                             -float(np.mean(res[f"n{n}__{m}__nll"][mask]))])   # loglik
    with open(os.path.join(outdir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "region", "method", "sd_ratio_to_exact", "coverage_95", "loglik"])
        w.writerows(rows)
    lines = [f"{'n':>5} {'region':>8} {'method':>8} {'sd/exact':>9} {'cov95':>7} {'loglik':>8}"]
    lines += [f"{r[0]:>5} {r[1]:>8} {r[2]:>8} {r[3]:>9.3f} {r[4]:>7.3f} {r[5]:>8.3f}" for r in rows]
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write(text + "\n")


def figures(res, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_test, ns = res["x_test"], [int(n) for n in res["ns"]]
    k = len(ns)

    def shade(ax):
        ax.axvspan(*TRAIN_RANGE, color=TRAIN_SHADE, alpha=0.8, lw=0, label="training range")

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=200)

    # Fig 1: predictive sd vs x
    fig, axes = plt.subplots(1, k, figsize=(4.2 * k, 3.6), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], ns):
        shade(ax)
        for m in METHODS:
            ax.plot(x_test, res[f"n{n}__{m}__sd"], label=m, **STYLE[m])
        ax.set(title=f"n = {n}", xlabel="x")
    axes[0][0].set_ylabel("predictive sd")
    axes[0][0].legend(fontsize=8)
    save(fig, "fig1_predictive_sd")

    # Fig 2: 95% intervals for one data set
    fig, axes = plt.subplots(1, k, figsize=(4.2 * k, 3.6), squeeze=False)
    for ax, n in zip(axes[0], ns):
        shade(ax)
        ax.scatter(res[f"n{n}__x_train"], res[f"n{n}__y_train"], s=6, color=TRAIN_POINTS,
                   alpha=0.5, label="training data")
        ax.plot(x_test, res[f"n{n}__fit"], color="#4A4A4A", lw=1, label="fit")
        for m in ("exact", "SSLA", "ASSLA"):
            ax.plot(x_test, res[f"n{n}__{m}__lo"], **STYLE[m], label=f"{m} 95%")
            ax.plot(x_test, res[f"n{n}__{m}__hi"], **STYLE[m])
        ax.set(title=f"n = {n}", xlabel="x")
    axes[0][0].set_ylabel("y")
    axes[0][0].legend(fontsize=7)
    save(fig, "fig2_intervals")

    # Fig 3: coverage of the 95% interval vs x
    fig, axes = plt.subplots(1, k, figsize=(4.2 * k, 3.6), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], ns):
        shade(ax)
        ax.axhline(0.95, color="k", lw=0.8)
        for m in METHODS:
            ax.plot(x_test, res[f"n{n}__{m}__cov95"], label=m, **STYLE[m])
        ax.set(title=f"n = {n}", xlabel="x")
    axes[0][0].set_ylabel("coverage of 95% interval")
    axes[0][0].legend(fontsize=8)
    save(fig, "fig3_coverage")

    # Fig 4: ASSLA's curvature term vs x (it varies with x, but not with y)
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    shade(ax)
    for n, st in zip(ns, N_STYLES * 3):
        ax.plot(x_test, res[f"n{n}__curvature"], lw=2, label=f"n = {n}", **st)
    ax.set(xlabel="x", ylabel=r"$-\frac{1}{2}(\log|\tilde{J}| - \log|J|)$")
    ax.legend(fontsize=8)
    save(fig, "fig4_assla_curvature")
    plt.close("all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", nargs="+", type=int, default=[10, 100, 1000])
    ap.add_argument("--reps", type=int, default=200, help="data sets per n")
    ap.add_argument("--sigma", type=float, default=10.0)
    ap.add_argument("--prior-var", type=float, default=1e6)
    ap.add_argument("--x-max", type=float, default=15.0, help="test inputs in [-x_max, x_max]")
    ap.add_argument("--n-candidates", type=int, default=GRID_N)
    ap.add_argument("--candidate-scale", type=float, default=8.0,
                    help="candidate range in sd of the training targets")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    outdir = os.path.join(ROOT, "results", "blr")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "results.npz")
    if args.plot_only:
        with np.load(path) as f:
            res = dict(f)
    else:
        res = run(args)
        np.savez(path, **res)
    summary(res, outdir)
    figures(res, outdir)
    print(f"\nwrote {outdir}")


if __name__ == "__main__":
    main()
