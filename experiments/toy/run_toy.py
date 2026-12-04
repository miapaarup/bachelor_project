"""Toy experiment: train MAP networks, run the chosen methods, evaluate per region.

    python experiments/toy/run_toy.py                          # all methods, 10 seeds
    python experiments/toy/run_toy.py --methods plugin laplace
    python experiments/toy/run_toy.py --seeds 2                # quick check
    python experiments/toy/run_toy.py --retrain                # ignore cached MAP networks

ASSLA and SSLA are evaluated at candidate values y_hat + evenly spaced offsets (the
authors' rule), by default 301 over +- 5 sd of the training targets, and the density is
normalised on that grid. The authors' own setting (20 candidates over +- 1.96 sd, KDE):
    python experiments/toy/run_toy.py --density kde --n-candidates 20 --candidate-scale 1.96

Outputs in results/toy/<problem>/:
    map/seed_<k>.npz       trained networks (reused on later runs)
and, per candidate setting, in results/toy/<problem>/<density>_n<n>_scale<scale>/:
    summary.txt / .json    per method and region: sd, coverage, NLL, error of the mean,
                           and for ASSLA/SSLA the edge-weight diagnostic
    predictions.npz        predictive mean, sd and 95% interval per method and seed;
                           --plot-only redraws the figures from it in seconds
    map_fits.png           data and MAP fits
    intervals.png          95% intervals of every method, for seed 0
    uncertainty.png        predictive and epistemic sd per x, all methods

SSLA retrains the network for every test input and candidate value, so it dominates the
run time. The retrainings are run in batches (see methods/ssla.py), which makes this
much faster than one after another. --workers 2 runs seeds in parallel.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from gapuq.candidates import GRID_N, GRID_SCALE  # noqa: E402
from gapuq.data import PROBLEMS  # noqa: E402
from gapuq.evaluate import score, summarise_by_region  # noqa: E402
from gapuq.methods import METHODS  # noqa: E402
from gapuq.mlp import MLP  # noqa: E402
from gapuq.train import Posterior, train_map  # noqa: E402

COLOURS = {"plugin": "#E8590C", "laplace": "#1C7ED6", "assla": "#2B8A3E", "ssla": "#AE3EC9",
           "hmc": "#212529"}
N_EVAL = 81          # test inputs on the evaluation grid (shared by all methods)
REGION_SHADES = {"data": "#FFFFFF", "between": "#F1F3F5", "outside": "#E9ECEF"}


# ---------------------------------------------------------------------- training
def get_map(problem, net, seed, outdir, retrain, adam_steps):
    """Train the MAP network for one seed, or load it if it was trained before."""
    path = os.path.join(outdir, "map", f"seed_{seed}.npz")
    X, y = problem.sample_train(seed)
    post = Posterior(net, X, y, problem.noise_sd, net.prior_var())
    if os.path.exists(path) and not retrain:
        d = np.load(path)
        return post, torch.as_tensor(d["theta"]), json.loads(str(d["info"]))
    t0 = time.time()
    theta, info = train_map(post, seed, adam_steps=adam_steps)
    info["rmse_train"] = float(np.sqrt(np.mean((y - net.predict(theta, X)) ** 2)))
    info["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, theta=theta.numpy(), info=json.dumps(info))
    return post, theta, info


# ---------------------------------------------------------------------- figures
def shade(ax, xs, labels):
    for r, c in REGION_SHADES.items():
        ax.fill_between(xs, 0, 1, where=labels == r, color=c, lw=0,
                        transform=ax.get_xaxis_transform(), zorder=0)
    for r in REGION_SHADES:
        idx = np.where(labels == r)[0]
        for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            ax.text(xs[seg].mean(), 0.97, r, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color="#868E96")


def plot_data(problem, net, runs, preds, methods, xs, labels):
    """Everything the figures need, as plain arrays (saved to predictions.npz)."""
    d = {"xs": xs, "labels": labels.astype(str), "methods": np.array(methods),
         "names": np.array([METHODS[m].NAME for m in methods]),
         "X0": runs[0]["post"].X.numpy().ravel(), "y0": runs[0]["post"].y.numpy(),
         "map_curves": np.array([net.predict(r["theta"], xs[:, None]) for r in runs])}
    for m in methods:
        lo, hi = zip(*[p.interval(0.95) for p in preds[m]])
        d[f"{m}__mean"] = np.array([p.mean for p in preds[m]])
        d[f"{m}__sd"] = np.array([p.sd for p in preds[m]])
        d[f"{m}__lo95"], d[f"{m}__hi95"] = np.array(lo), np.array(hi)
        eps = [p.epistemic_sd for p in preds[m]]
        if all(e is not None for e in eps):
            d[f"{m}__eps"] = np.array(eps)
    return d


def make_figures(problem, d, outdir):
    """Draw all figures from plot data (see plot_data). Seed 0 is the first run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs, labels = d["xs"], d["labels"].astype(object)
    methods = [str(m) for m in d["methods"]]
    names = dict(zip(methods, [str(n) for n in d["names"]]))

    # 1) data and MAP fits
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax in axes:
        shade(ax, xs, labels)
        ax.plot(xs, problem.f(xs), color="#212529", lw=1.5, label="true function")
        ax.set(xlabel="x", xlim=problem.x_range, ylim=(-3, 3.3))
    axes[0].scatter(d["X0"], d["y0"], s=8, color="#495057", zorder=3, label="training data")
    axes[0].plot(xs, d["map_curves"][0], color=COLOURS["laplace"], lw=2, label="MAP network")
    for curve in d["map_curves"]:
        axes[1].plot(xs, curve, color=COLOURS["laplace"], lw=1, alpha=.6)
    axes[0].set(ylabel="y", title="Seed 0: data and MAP fit")
    axes[1].set(title=f"MAP fits, all {len(d['map_curves'])} seeds")
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "map_fits.png"), dpi=200)

    # 2) 95% intervals per method, seed 0
    ncol = min(2, len(methods))
    nrow = -(-len(methods) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.8 * nrow), sharey=True,
                             squeeze=False)
    for ax in axes.flat[len(methods):]:
        ax.set_visible(False)
    for ax, m in zip(axes.flat, methods):
        c = COLOURS.get(m, "#868E96")
        shade(ax, xs, labels)
        ax.fill_between(xs, d[f"{m}__lo95"][0], d[f"{m}__hi95"][0], color=c, alpha=.3,
                        label="95% interval")
        ax.plot(xs, d[f"{m}__mean"][0], color=c, lw=1.5, label="predictive mean")
        ax.plot(xs, problem.f(xs), color="#212529", lw=1, ls="--", label="true function")
        ax.scatter(d["X0"], d["y0"], s=5, color="#495057", zorder=3)
        ax.set(title=names[m], xlabel="x", xlim=problem.x_range, ylim=(-3, 3.3))
    for row in axes:
        row[0].set_ylabel("y")
    axes[0][0].legend(loc="lower left", fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "intervals.png"), dpi=200)

    # 3) predictive sd and epistemic sd per x, median over seeds
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for m in methods:
        c = COLOURS.get(m, "#868E96")
        axes[0].plot(xs, np.median(d[f"{m}__sd"], 0), color=c, lw=2, label=names[m])
        if f"{m}__eps" in d:
            eps = d[f"{m}__eps"]
            axes[1].plot(xs, np.median(eps, 0), color=c, lw=2, label=names[m])
            axes[1].fill_between(xs, eps.min(0), eps.max(0), color=c, alpha=.15)
    for ax, title in zip(axes, ["Predictive sd (median over seeds)",
                                "Epistemic sd of f(x), without noise (median, range over seeds)"]):
        shade(ax, xs, labels)
        ax.axhline(problem.noise_sd, color="#868E96", lw=1, ls="--", label=f"noise sd ({problem.noise_sd})")
        ax.set(xlabel="x", xlim=problem.x_range, ylim=(0, None), title=title)
        ax.legend(loc="center left", bbox_to_anchor=(0, 0.6), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "uncertainty.png"), dpi=200)
    plt.close("all")


# ---------------------------------------------------------------------- methods
CANDIDATE_METHODS = ("assla", "ssla")    # methods evaluated at candidate values


def run_methods(methods, post, theta, x_eval, cand_kw, threads, hmc_kw, ssla_kw=None):
    torch.set_num_threads(threads)        # avoid workers competing for the same cores
    out = {}
    for m in methods:
        t0 = time.time()
        kw = cand_kw if m in CANDIDATE_METHODS else {}
        if m == "ssla":
            kw = {**kw, **(ssla_kw or {})}
        if m == "hmc":
            kw = hmc_kw
        if m in ("ssla", "hmc"):
            kw = {**kw, "progress": True}
        out[m] = (METHODS[m].predict(post, theta, x_eval, **kw), time.time() - t0)
    return out


# ---------------------------------------------------------------------- merging
def merge_previous(resdir, summary, d, diagnostics, args, xs):
    """Add the methods of an earlier run in the same results folder (same problem, seeds
    and candidate setting) that were not run now, so that e.g. HMC can be run on its own
    and appear in one table and one set of figures with the other methods."""
    sum_path = os.path.join(resdir, "summary.json")
    pred_path = os.path.join(resdir, "predictions.npz")
    if args.fresh or not (os.path.exists(sum_path) and os.path.exists(pred_path)):
        return summary, d, diagnostics
    with open(sum_path) as fh:
        old = json.load(fh)
    with np.load(pred_path) as f:
        d_old = dict(f)
    if old.get("seeds") != args.seeds or not np.allclose(d_old["xs"], xs):
        # never stop here: the new results must be saved whatever happened before
        print(f"(the earlier results in {resdir} used {old.get('seeds')} seeds; they are "
              f"replaced by this run's table)")
        return summary, d, diagnostics
    old_methods = [str(m) for m in d_old["methods"]]
    names = dict(zip(old_methods, [str(n) for n in d_old["names"]]))
    names.update(zip([str(m) for m in d["methods"]], [str(n) for n in d["names"]]))
    for m in old_methods:
        if m in summary:
            continue                                   # rerun now: the new result replaces it
        summary[m] = old["summary"][m]
        for k, v in d_old.items():
            if k.startswith(f"{m}__"):
                d[k] = v
        if m in old.get("candidate_diagnostics", {}):
            diagnostics.setdefault(m, old["candidate_diagnostics"][m])
    for m, regions in summary.items():                 # older runs stored only the NLL
        for vals in regions.values():
            if "loglik" not in vals and "nll" in vals:
                vals["loglik"] = [-vals["nll"][0], vals["nll"][1]]
    methods = [m for m in METHODS if m in summary]
    d["methods"] = np.array(methods)
    d["names"] = np.array([names[m] for m in methods])
    print(f"(added to the previous results in this folder: "
          f"{', '.join(m for m in methods if m not in args.methods)})")
    return summary, d, diagnostics


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="sine_two_clusters", choices=list(PROBLEMS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=50)
    ap.add_argument("--adam-steps", type=int, default=20_000)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="seeds run in parallel")
    ap.add_argument("--plot-only", action="store_true",
                    help="only redraw the figures from a previous run's predictions.npz")
    ap.add_argument("--hmc-step", nargs=2, type=float, default=[0.001, 0.0015],
                    help="HMC step size, drawn uniformly per iteration (Foong: 0.001 0.0015)")
    ap.add_argument("--hmc-leapfrog", nargs=2, type=int, default=[5, 10],
                    help="HMC leapfrog steps, drawn uniformly per iteration (Foong: 5 10)")
    ap.add_argument("--hmc-burn", type=int, default=10_000, help="HMC burn-in (Foong: 10000)")
    ap.add_argument("--hmc-keep", type=int, default=20_000, help="HMC kept iterations (Foong: 20000)")
    ap.add_argument("--hmc-thin", type=int, default=20, help="use every thin-th kept iteration")
    ap.add_argument("--hmc-chains", type=int, default=2, help="independent chains (R-hat check)")
    ap.add_argument("--hmc-mass", choices=["identity", "laplace", "jacobi"], default="identity",
                    help="HMC mass matrix: identity (Foong), diagonal from the Laplace "
                         "variances (Neal, 2011), or 1/diag(GGN) (jacobi); see methods/hmc.py")
    ap.add_argument("--hmc-check", action="store_true",
                    help="only print the leapfrog stability limit per seed and mass matrix")
    ap.add_argument("--fresh", action="store_true",
                    help="start a new results table instead of adding these methods to the "
                         "previous run in the same results folder")
    ap.add_argument("--density", choices=["grid", "kde"], default="grid",
                    help="ASSLA/SSLA: normalise on the candidate grid, or the authors' KDE")
    ap.add_argument("--n-candidates", type=int, default=GRID_N, help="ASSLA/SSLA (authors: 20)")
    ap.add_argument("--candidate-scale", type=float, default=GRID_SCALE,
                    help="candidate range in sd of the training targets (authors: 1.96)")
    ap.add_argument("--refit-steps", type=int, default=1000,
                    help="SSLA: Adam steps per refit (checked in Experiment 2a)")
    ap.add_argument("--curvature-prior", action="store_true",
                    help="ASSLA/SSLA: add the prior to the curvature (Algorithm 1). Default: "
                         "curvature of the log-likelihood only + jitter (derivation and "
                         "authors' code)")
    ap.add_argument("--jitter", type=float, default=1e-6,
                    help="ASSLA/SSLA: jitter added to the curvature when the prior is left out "
                         "(authors' code: 1e-6)")
    args = ap.parse_args()

    problem = PROBLEMS[args.problem]
    net = MLP(n_in=1, n_hidden=args.hidden)
    outdir = os.path.join(ROOT, "results", "toy", problem.name)
    # the folder name only records SSLA settings that differ from the defaults, so that a
    # rerun of SSLA with the default settings lands in (and updates) the existing folder
    extra = ""
    if args.refit_steps != 1000:
        extra += f"_steps{args.refit_steps}"
    if args.curvature_prior:
        extra += "_curvprior"
    elif args.jitter != 1e-6:
        extra += f"_jitter{args.jitter:g}"
    resdir = os.path.join(outdir, f"{args.density}_n{args.n_candidates}"
                                  f"_scale{args.candidate_scale:g}_seeds{args.seeds}{extra}")
    os.makedirs(resdir, exist_ok=True)
    cand_kw = {"n_candidates": args.n_candidates, "scale": args.candidate_scale,
               "density": args.density, "curvature_prior": args.curvature_prior,
               "jitter": args.jitter}
    ssla_kw = {"refit_steps": args.refit_steps}
    curv_text = ("prior in the curvature (Algorithm 1)" if args.curvature_prior else
                 f"curvature of the log-likelihood only + jitter {args.jitter:g}")
    pred_path = os.path.join(resdir, "predictions.npz")
    if args.plot_only:
        if not os.path.exists(pred_path):
            sys.exit(f"no saved predictions in {resdir}; run without --plot-only first")
        with np.load(pred_path) as f:
            make_figures(problem, dict(f), resdir)
        print(f"redrew figures in {resdir}")
        return
    x_eval = problem.eval_grid(N_EVAL)
    xs = x_eval.ravel()
    labels = problem.region_of(xs)

    # 1) MAP networks
    runs = []
    for seed in range(args.seeds):
        post, theta, info = get_map(problem, net, seed, outdir, args.retrain, args.adam_steps)
        print(f"seed {seed}: train RMSE {info['rmse_train']:.3f}, "
              f"gradient norm after training {info['grad_norm']:.1e}", flush=True)
        runs.append({"post": post, "theta": theta, "info": info})

    if args.hmc_check:
        from gapuq.methods import hmc
        print("\nLargest stable HMC step size (start with about 1/3 to 1/2 of it):")
        for seed, r in enumerate(runs):
            lims = {m: hmc.stability_limit(r["post"], r["theta"], m) for m in hmc.MASSES}
            print(f"  seed {seed}: " + ", ".join(f"{m} {v:.2e}" for m, v in lims.items()))
        return

    # 2) methods (one job per seed)
    threads = max(1, (os.cpu_count() or 1) // max(1, args.workers))
    hmc_kw = {"step_range": tuple(args.hmc_step), "leapfrog_range": tuple(args.hmc_leapfrog),
              "n_burn": args.hmc_burn, "n_keep": args.hmc_keep, "thin": args.hmc_thin,
              "n_chains": args.hmc_chains, "mass": args.hmc_mass}
    jobs = [(args.methods, r["post"], r["theta"], x_eval, cand_kw, threads, hmc_kw, ssla_kw)
            for r in runs]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            results = list(ex.map(run_methods, *zip(*jobs)))
    else:
        results = [run_methods(*j) for j in jobs]
    preds = {m: [res[m][0] for res in results] for m in args.methods}
    backup = plot_data(problem, net, runs, preds, args.methods, xs, labels)
    np.savez(os.path.join(resdir, f"backup_{'_'.join(args.methods)}.npz"), **backup)
    scores = {m: [score(p, problem.f(xs), problem.noise_sd) for p in preds[m]] for m in args.methods}
    diagnostics = {}
    for m in args.methods:
        secs = sum(res[m][1] for res in results)
        extra = ""
        if m in CANDIDATE_METHODS:
            # weight on the two outermost candidates; large values mean the candidate
            # range cuts off the predictive distribution
            edge = np.array([p.info["edge_weight"] for p in preds[m]])     # (seeds, x)
            diagnostics[m] = {r: {"edge_weight_median": float(np.median(edge[:, labels == r])),
                                  "edge_weight_max": float(np.max(edge[:, labels == r]))}
                              for r in ("data", "between", "outside")}
            extra = "  edge weight (max): " + ", ".join(
                f"{r} {d['edge_weight_max']:.2f}" for r, d in diagnostics[m].items())
        if m == "hmc":
            acc = [p.info["acceptance"] for p in preds[m]]
            rhat = [p.info["rhat_max"] for p in preds[m]]
            diagnostics[m] = {"acceptance": acc, "rhat_max": rhat, "settings": hmc_kw}
            extra = (f"  acceptance {np.mean(acc):.2f}, largest split R-hat of f(x) "
                     f"{np.max(rhat):.3f} (near 1: chains agree); step {args.hmc_step}, "
                     f"leapfrog {args.hmc_leapfrog}, {args.hmc_chains} chains, mass {args.hmc_mass}; "
                     f"stability limit {np.mean([p.info['stability_limit'] for p in preds[m]]):.2e}")
        print(f"{METHODS[m].NAME}: {secs:.1f}s{extra}", flush=True)

    # 3) summary, merged with the methods of a previous run in the same folder
    summary = {m: summarise_by_region(scores[m], labels) for m in args.methods}
    d = plot_data(problem, net, runs, preds, args.methods, xs, labels)
    summary, d, diagnostics = merge_previous(resdir, summary, d, diagnostics, args, xs)
    methods = [str(m) for m in d["methods"]]
    cols = ["sd", "cov50", "cov95", "loglik", "abs_err"]
    head = f"{'method':20s} {'region':8s} " + " ".join(f"{c:>15s}" for c in cols)
    lines = [f"Problem: {problem.description}",
             f"ASSLA/SSLA candidates: n = {args.n_candidates}, range ±{args.candidate_scale:g} "
             f"sd of the training targets, density: {args.density}; {curv_text}; "
             f"SSLA refit steps: {args.refit_steps}",
             f"{args.seeds} seeds; mean ± sd over seeds. Coverage and loglik (held-out log-likelihood, higher is better) "
             "are exact expectations under the true distribution.", "", head, "-" * len(head)]
    for m in methods:
        for r, vals in summary[m].items():
            lines.append(f"{METHODS[m].NAME:20s} {r:8s} " +
                         " ".join(f"{vals[c][0]:8.3f} ±{vals[c][1]:5.3f}" for c in cols))
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(resdir, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(resdir, "summary.json"), "w") as fh:
        json.dump({"problem": problem.description, "seeds": args.seeds, "candidates": cand_kw,
                   "ssla": ssla_kw,
                   "summary": summary, "candidate_diagnostics": diagnostics,
                   "map": [r["info"] for r in runs]}, fh, indent=2)

    np.savez(pred_path, **d)
    make_figures(problem, d, resdir)
    print(f"\nwrote {resdir}")


if __name__ == "__main__":
    main()
