"""Figures and table for the running example of the theory chapter
(src/gapuq/running_example.py): one scalar parameter, prior N(0, s^2), Bernoulli data.

    python experiments/running_example/run_running_example.py
    python experiments/running_example/run_running_example.py --prior-sd 2 --n 1 --h 1

Outputs in results/running_example/ (or --out):
    re_bayes.pdf           prior, likelihood and posterior (Bayes' rule)
    re_approximations.pdf  HMC, VI and Laplace against the exact posterior
    re_n_plus_1.pdf        posterior for n and n+1 (y* = 0 and 1); SSLA and ASSLA terms
    re_predictive.pdf      p(y*=1 | D) of every method minus the exact one, against n
    table.csv, table.tex   p(y*=1 | D) per method for a few data sets
    summary.json           all numbers, incl. HMC diagnostics
Each figure is also saved as .png.
"""
import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from gapuq import running_example as re  # noqa: E402

# Colours and line styles as in Experiments 1-2 (decisions log), plus three new ones
STYLE = {
    "exact":    dict(color="#3C1361", ls="-",  lw=1.8),
    "SSLA":     dict(color="#E91E63", ls="--", lw=1.6),
    "ASSLA":    dict(color="#9575CD", ls=":",  lw=2.0),
    "plug-in":  dict(color="#F48FB1", ls="-.", lw=1.6),
    "Laplace":  dict(color="#3B7DD8", ls="--", lw=1.6),
    "VI":       dict(color="#6FA8DC", ls=(0, (5, 1, 1, 1)), lw=1.6),
    "HMC":      dict(color="#B39DDB"),
}
C_PRIOR, C_LIK = "#F48FB1", "#3B7DD8"

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def theta_range(m, num=1000):
    """Plot range scaled with the prior: the posterior lies within it for any data."""
    s = m.prior_sd
    return np.linspace(-2.5 * s, 3.2 * s, num)


def data_label(m):
    return rf"$n={m.n},\ h={m.h}$"


# ------------------------------------------------------------------ figure 1: Bayes' rule
def fig_bayes(models, out):
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 2.6))
    for ax, m in zip(np.atleast_1d(axes), models):
        t = theta_range(m)
        ax.plot(t, np.exp(m.log_prior(t)), color=C_PRIOR, ls="--", lw=1.5, label=r"prior $\pi(\theta)$")
        ax.plot(t, re.exact_posterior(m, t), **STYLE["exact"], label=r"posterior $p(\theta\mid\mathcal{D})$")
        ax.fill_between(t, re.exact_posterior(m, t), color=STYLE["exact"]["color"], alpha=0.08, lw=0)
        ax2 = ax.twinx()           # likelihood is a probability in theta, not a density
        ax2.plot(t, np.exp(m.log_lik(t)), color=C_LIK, ls=":", lw=1.8,
                 label=r"likelihood $p(\mathcal{D}\mid\theta)$ (right axis)")
        ax2.set_ylim(0, None)
        ax2.spines["top"].set_visible(False)
        ax2.tick_params(axis="y", colors=C_LIK)
        ax.set_ylim(0, None)
        ax.set_xlabel(r"$\theta$")
        ax.set_title(data_label(m), fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("density")
    h1, l1 = np.atleast_1d(axes)[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.1), fontsize=8.5)
    fig.tight_layout()
    save(fig, out, "re_bayes")


# ------------------------------------------------------------------ figure 2: approximations
def fig_approximations(m, out, hmc_samples):
    t = theta_range(m)
    exact = re.exact_posterior(m, t)
    lap_m, lap_sd, _ = re.laplace(m)
    vi_m, vi_sd, _ = re.vi_gaussian(m)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.5), sharey=True)
    axes[0].hist(hmc_samples.ravel(), bins=80, density=True, color=STYLE["HMC"]["color"],
                 alpha=0.7, label="HMC samples")
    axes[1].plot(t, norm.pdf(t, vi_m, vi_sd), **STYLE["VI"], label=r"VI $q(\theta)$")
    axes[2].plot(t, norm.pdf(t, lap_m, lap_sd), **STYLE["Laplace"],
                 label=r"Laplace $\mathcal{N}(\hat\theta, J^{-1})$")
    axes[2].axvline(lap_m, color="0.5", lw=0.6)
    axes[2].text(lap_m, 0.02, r" $\hat\theta$", color="0.4", fontsize=9)
    titles = ["(a) MCMC (HMC)", "(b) Variational inference", "(c) Laplace"]
    for ax, title in zip(axes, titles):
        ax.plot(t, exact, **STYLE["exact"], label="exact posterior")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(r"$\theta$")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("density")
    fig.tight_layout()
    save(fig, out, "re_approximations")


# ------------------------------------------------------------------ figure 3: n and n+1
def fig_n_plus_1(m, out):
    t = theta_range(m)
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.7), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax = axes[0]
    cases = [(m, "exact", r"$p(\theta\mid\mathcal{D})$"),
             (m.add(1), "SSLA", r"$p(\theta\mid\mathcal{D}, y^*=1)$"),
             (m.add(0), "Laplace", r"$p(\theta\mid\mathcal{D}, y^*=0)$")]
    for mm, key, lab in cases:
        st = dict(STYLE[key]); st["ls"] = "-"
        ax.plot(t, re.exact_posterior(mm, t), **st, label=lab)
        mu, sd, _ = re.laplace(mm)
        ax.plot(t, norm.pdf(t, mu, sd), color=st["color"], ls=":", lw=1.1)
    ax.plot([], [], color="0.4", ls=":", lw=1.1, label="Laplace approximations")
    ax.set_xlabel(r"$\theta$"); ax.set_ylabel("density"); ax.set_ylim(0, None)
    ax.set_title(r"(a) Posterior for $n$ and $n+1$", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    for ax, fn, title in [(axes[1], re.ssla_terms, "(b) SSLA terms"),
                          (axes[2], re.assla_terms, "(c) ASSLA terms")]:
        terms = [fn(m, y) for y in (0, 1)]
        x = np.arange(2)
        ax.bar(x - 0.18, [d["fit"] for d in terms], 0.34, color="#B39DDB", label="fit")
        ax.bar(x + 0.18, [d["curvature"] for d in terms], 0.34, color="#3C1361", label="curvature")
        ax.axhline(0, color="0.3", lw=0.6)
        for xi, d in zip(x, terms):
            ax.text(xi - 0.18, d["fit"], f"{d['fit']:.2f}", ha="center", va="top", fontsize=7)
            ax.text(xi + 0.18, d["curvature"], f"{d['curvature']:.3f}", ha="center", va="top", fontsize=7, color="0.2")
        ax.set_xticks(x, [r"$y^*=0$", r"$y^*=1$"])
        ax.set_title(title, fontsize=10)
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    lo = min(axes[1].get_ylim()[0], axes[2].get_ylim()[0])
    for ax in axes[1:]:
        ax.set_ylim(1.15 * lo, 0.15)
    axes[1].set_ylabel("log-probability term")
    fig.suptitle(data_label(m), y=1.02, fontsize=10)
    fig.tight_layout()
    save(fig, out, "re_n_plus_1")


# ------------------------------------------------------------------ figure 4: predictive vs n
def predictive_vs_n(prior_sd, frac=0.8, ns=(5, 10, 20, 50, 100, 200, 500, 1000)):
    """Data sets with exactly a fraction frac of ones (n multiple of 5)."""
    rows = []
    for n in ns:
        m = re.ScalarBernoulli(n, int(round(frac * n)), prior_sd)
        rows.append({"n": n, "h": m.h, **{k: f(m) for k, f in re.METHODS.items()}})
    return rows


def fig_predictive(rows, out):
    ns = np.array([r["n"] for r in rows])
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    for k in ["plug-in", "ASSLA", "Laplace", "VI", "SSLA"]:
        ax.plot(ns, [r[k] - r["exact"] for r in rows], marker="o", ms=3, **STYLE[k], label=k)
    ax.axhline(0, **STYLE["exact"], label="exact")
    ax.set_xscale("log")
    ax.set_xlabel(r"$n$ (with $h = 0.8\,n$)")
    ax.set_ylabel(r"$p(y^*=1\mid\mathcal{D}) - $ exact")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    save(fig, out, "re_predictive")


# ------------------------------------------------------------------ table
def table(datasets, prior_sd, seed):
    rows = []
    for n, h in datasets:
        m = re.ScalarBernoulli(n, h, prior_sd)
        rows.append({"n": n, "h": h, **re.all_predictives(m, with_hmc=True, seed=seed)})
    return rows


def write_table(rows, out):
    cols = ["exact", "plug-in", "Laplace", "Laplace (probit)", "VI", "HMC", "SSLA", "ASSLA"]
    with open(os.path.join(out, "table.csv"), "w") as f:
        f.write("n,h," + ",".join(cols) + ",HMC acceptance,HMC split R-hat\n")
        for r in rows:
            f.write(f"{r['n']},{r['h']}," + ",".join(f"{r[c]:.4f}" for c in cols)
                    + f",{r['HMC acceptance']:.3f},{r['HMC split R-hat']:.4f}\n")
    with open(os.path.join(out, "table.tex"), "w") as f:
        f.write("\\begin{tabular}{rr " + "c" * len(cols) + "}\n\\toprule\n")
        f.write("$n$ & $h$ & " + " & ".join(cols) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(f"{r['n']} & {r['h']} & " + " & ".join(f"{r[c]:.3f}" for c in cols) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prior-sd", type=float, default=3.0)
    ap.add_argument("--n", type=int, default=1, help="data set of the running example")
    ap.add_argument("--h", type=int, default=1, help="number of ones in it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("results", "running_example"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m = re.ScalarBernoulli(args.n, args.h, args.prior_sd)
    samples, acc, rhat = re.hmc(m, seed=args.seed)
    print(f"Running example: {data_label(m)}, prior N(0, {args.prior_sd}^2)")
    print(f"  HMC: acceptance {acc:.3f}, split R-hat {rhat:.4f}")

    fig_bayes([m, re.ScalarBernoulli(10, 8, args.prior_sd)], args.out)
    fig_approximations(m, args.out, samples)
    fig_n_plus_1(m, args.out)
    rows_n = predictive_vs_n(args.prior_sd)
    fig_predictive(rows_n, args.out)

    datasets = [(args.n, args.h), (3, 2), (10, 8), (100, 80)]
    datasets = list(dict.fromkeys(datasets))           # drop a duplicate of the main one
    rows = table(datasets, args.prior_sd, args.seed)
    write_table(rows, args.out)

    t_hat, J = re.map_newton(m)
    summary = {
        "prior_sd": args.prior_sd, "n": args.n, "h": args.h,
        "theta_hat": t_hat, "J": J, "laplace_sd": 1 / np.sqrt(J),
        "exact_posterior_mean_sd": re.exact_moments(m),
        "vi_mean_sd_elbo": re.vi_gaussian(m), "log_evidence": re.log_evidence(m),
        "ssla_terms": {y: re.ssla_terms(m, y) for y in (0, 1)},
        "assla_terms": {y: re.assla_terms(m, y) for y in (0, 1)},
        "table": rows, "predictive_vs_n": rows_n,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n  p(y*=1 | D):")
    for r in rows:
        print(f"  n={r['n']:>3} h={r['h']:>3}: " + "  ".join(
            f"{k} {r[k]:.4f}" for k in ["exact", "plug-in", "Laplace", "VI", "HMC", "SSLA", "ASSLA"]))
    print(f"\nOutputs in {args.out}")


if __name__ == "__main__":
    main()
