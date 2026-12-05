"""Experiment 2a: how SSLA's own settings affect its predictive (preliminary to Exp 2b).

Rodemann et al. use 20 candidate values per test input ("Monte Carlo samples", App. C.4),
spread over +-1.96 sd of the training targets in their code, and refit with at most 10
epochs; the paper does not say how these were chosen or whether they matter. Before the
main comparison (Experiment 2b, run_toy.py), this script varies one SSLA setting at a
time on the toy problem, keeping the others at the baseline:

    study        values                                   baseline
    refit        Adam steps per refit: 100 300 1000 3000  1000
    candidates   number: 21 61 121 301 (paper: 20)         121
    range        +- 1.96 (paper), 3, 5 sd of targets       3
    density      grid (ours) vs the paper's KDE            grid
    curvature    jitter 1e-8, 1e-6, 1e-4; prior in         prior out, jitter 1e-6

Settings for Exp 2b are chosen by STABILITY, not by the best score: the smallest number
of candidates / refit steps beyond which SSLA's answer no longer changes, a range wide
enough that the edge weight (probability on the outermost candidates) is ~0, and a
jitter small enough not to matter. Two built-in checks:
  * edge weight ~ 0, otherwise the range cuts off the distribution;
  * ASSLA must equal the plug-in (its curvature term cancels), so the gap between them
    measures the error of the candidate grid itself.

Cost: the refits dominate. They depend only on (number of candidates, range, refit
steps); the density (grid/KDE) and the curvature versions are computed from the same
refits, so those two studies cost almost nothing extra. Every refit set is saved as soon
as it is done (results/toy/<problem>/sensitivity/scores/), so the script can be stopped
and rerun: finished sets are loaded, not recomputed.

By default it uses seeds 10, 11, 12, i.e. different data sets from Exp 2b (seeds 0-9).

    python experiments/toy/run_sensitivity.py                      # all studies, 3 seeds
    python experiments/toy/run_sensitivity.py --study refit        # start with this one
    python experiments/toy/run_sensitivity.py --seeds 1 --study refit   # quick check
    python experiments/toy/run_sensitivity.py --report-only        # table + figure from saved runs

Outputs in results/toy/<problem>/sensitivity/:
    summary.txt / summary.json   per study, setting and region: SSLA sd, coverage (95%),
                                 held-out log-likelihood, edge weight, run time, and the
                                 ASSLA - plug-in gap; for the KDE also the paper's reported
                                 sd (the kernel bandwidth)
    sensitivity.png              SSLA sd and 95% coverage per region against each setting
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_toy import N_EVAL, ROOT, get_map  # noqa: E402  (also puts src/ on the path)
from gapuq.candidates import neighborhood_candidates, to_predictive  # noqa: E402
from gapuq.data import PROBLEMS  # noqa: E402
from gapuq.evaluate import score, summarise_by_region  # noqa: E402
from gapuq.methods import METHODS, assla, ssla  # noqa: E402
from gapuq.mlp import MLP  # noqa: E402

REGIONS = ("data", "between", "outside")

# ------------------------------------------------------------------ the settings
BASE = {"n": 121, "scale": 3.0, "steps": 1000, "density": "grid",
        "curvature_prior": False, "jitter": 1e-6}
CURVATURES = [(False, 1e-8), (False, 1e-6), (False, 1e-4), (True, 0.0)]   # all scored per refit

STUDIES = {
    "refit": [("steps", v) for v in (100, 300, 1000, 3000)],
    "candidates": [("n", v) for v in (21, 61, 121, 301)],
    "range": [("scale", v) for v in (1.96, 3.0, 5.0)],
    "density": [("density", v) for v in ("grid", "kde")],
    "curvature": [("jitter", v) for v in (1e-8, 1e-6, 1e-4)] + [("curvature_prior", True)],
}
LABELS = {"refit": "Adam steps per refit", "candidates": "number of candidates",
          "range": "candidate range (sd of targets)", "density": "density",
          "curvature": "curvature"}


def setting(key, value):
    s = dict(BASE, **{key: value})
    if key == "curvature_prior" and value:
        s["jitter"] = 0.0
    if key == "jitter":                # the jitter study is always about leaving the prior out
        s["curvature_prior"] = False
    return s


def value_label(key, value):
    if key == "curvature_prior":
        return "prior in"
    if key == "jitter":
        return f"jitter {value:g}"
    return f"{value:g}" if isinstance(value, float) else str(value)


def curv_key(cp, jit):
    return "prior" if cp else f"jit{jit:g}"


# ------------------------------------------------------------------ refits (cached)
def ssla_scores(post, theta, x_eval, n, scale, steps, path):
    """SSLA log-densities at the candidates for every curvature version, from one set of
    refits; loaded from `path` if it was computed before."""
    if os.path.exists(path):
        d = np.load(path)
        return d["cands"], {k[3:]: d[k] for k in d.files if k.startswith("lp_")}, float(d["seconds"])
    y_hat = post.net.predict(theta, x_eval)
    cands = neighborhood_candidates(y_hat, post.y.numpy(), n=n, scale=scale)
    t0 = time.time()
    lps = ssla.log_ppd(post, theta, x_eval, cands, refit_steps=steps, curvatures=CURVATURES)
    secs = time.time() - t0
    lps = {curv_key(*c): v for c, v in lps.items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, cands=cands, seconds=secs, **{f"lp_{k}": v for k, v in lps.items()})
    return cands, lps, secs


def refit_sets(studies):
    """The distinct (n, scale, steps) combinations the chosen studies need."""
    need = set()
    for st in studies:
        for key, val in STUDIES[st]:
            s = setting(key, val)
            need.add((s["n"], s["scale"], s["steps"]))
    return sorted(need, key=lambda t: (t[2], t[0], t[1]))


def run_seed(problem_name, seed, hidden, adam_steps, studies, outdir, threads):
    """Train/load the MAP network for one seed and compute every refit set it needs."""
    torch.set_num_threads(threads)
    problem = PROBLEMS[problem_name]
    net = MLP(n_in=1, n_hidden=hidden)
    post, theta, _ = get_map(problem, net, seed, outdir, False, adam_steps)
    x_eval = problem.eval_grid(N_EVAL)
    for n, scale, steps in refit_sets(studies):
        path = os.path.join(outdir, "sensitivity", "scores",
                            f"seed{seed}_n{n}_scale{scale:g}_steps{steps}.npz")
        done = os.path.exists(path)
        _, _, secs = ssla_scores(post, theta, x_eval, n, scale, steps, path)
        print(f"seed {seed}: n {n}, range ±{scale:g}, {steps} steps: "
              f"{'loaded' if done else f'{secs:.0f}s'}", flush=True)
    return seed


# ------------------------------------------------------------------ evaluation
def evaluate(problem, outdir, seeds, hidden, adam_steps, studies):
    """Score every setting against the true function; per seed, then summarised."""
    net = MLP(n_in=1, n_hidden=hidden)
    x_eval = problem.eval_grid(N_EVAL)
    xs = x_eval.ravel()
    labels = problem.region_of(xs)
    f_true = problem.f(xs)
    results = {}
    for st in studies:
        results[st] = []
        for key, val in STUDIES[st]:
            s = setting(key, val)
            per_seed, per_seed_assla, gaps, secs = [], [], [], []
            for seed in seeds:
                post, theta, _ = get_map(problem, net, seed, outdir, False, adam_steps)
                path = os.path.join(outdir, "sensitivity", "scores",
                                    f"seed{seed}_n{s['n']}_scale{s['scale']:g}_steps{s['steps']}.npz")
                if not os.path.exists(path):
                    raise FileNotFoundError(f"{path} missing: run without --report-only first")
                cands, lps, sec = ssla_scores(post, theta, x_eval, s["n"], s["scale"], s["steps"], path)
                lp = lps[curv_key(s["curvature_prior"], s["jitter"])]
                if not np.all(np.isfinite(lp)):
                    print(f"skipping {st} = {value_label(key, val)} for seed {seed}: the "
                          "curvature was numerically not positive definite", flush=True)
                    continue
                p = to_predictive(cands, lp, s["density"])
                sc = score(p, f_true, problem.noise_sd)
                sc["edge"] = p.info["edge_weight"]
                if s["density"] == "kde":
                    sc["paper_sd"] = p.info["bandwidth"]     # what the authors' code reports
                per_seed.append(sc)
                secs.append(sec)
                # ASSLA vs plug-in on the same candidates: their gap is the grid error
                pa = to_predictive(cands, assla.log_ppd(post, theta, x_eval, cands), s["density"])
                pp = METHODS["plugin"].predict(post, theta, x_eval)
                sa, sp = score(pa, f_true, problem.noise_sd), score(pp, f_true, problem.noise_sd)
                gaps.append({"gap_sd": sa["sd"] - sp["sd"], "gap_cov95": sa["cov95"] - sp["cov95"]})
                per_seed_assla.append(sa)
            if not per_seed:                # failed for every seed (see the message above)
                results[st].append({"key": key, "value": val, "label": value_label(key, val),
                                    "is_base": False, "setting": s, "failed": True})
                continue
            summ = summarise_by_region(per_seed, labels)
            gsum = summarise_by_region(gaps, labels)
            for r in REGIONS:
                edge = np.array([ps["edge"][labels == r] for ps in per_seed])
                summ[r]["edge_max"] = float(edge.max())
                summ[r]["gap_sd"] = gsum[r]["gap_sd"]
                summ[r]["gap_cov95"] = gsum[r]["gap_cov95"]
            results[st].append({"key": key, "value": val, "label": value_label(key, val),
                                "is_base": s == BASE or (key in BASE and val == BASE[key]),
                                "setting": s, "summary": summ,
                                "seconds_per_seed": float(np.mean(secs))})
    return results


# ------------------------------------------------------------------ report
def write_report(results, problem, seeds, resdir):
    lines = [f"Experiment 2a: SSLA settings. Problem: {problem.description}",
             f"Seeds {list(seeds)}; mean ± sd over seeds. Baseline: {BASE}.",
             "One setting varied at a time. sd, cov95 (exact expected coverage of the 95% "
             "interval) and loglik (held-out log-likelihood, higher is better) are SSLA's.",
             "edge = largest probability on the two outermost candidates (should be ~0).",
             "ASSLA-plug-in = gap in sd between ASSLA and the plug-in on the same candidates "
             "(should be ~0: it is the error of the candidate grid).",
             "time = SSLA refit time per seed (s). paper sd = kernel bandwidth, what the "
             "authors' code reports as the sd (KDE only).", ""]
    head = (f"{'study':11s} {'setting':12s} {'region':8s} {'sd':>14s} {'cov95':>14s} "
            f"{'loglik':>15s} {'edge':>6s} {'ASSLA-plug-in':>14s} {'time':>7s} {'paper sd':>9s}")
    lines += [head, "-" * len(head)]
    for st, rows in results.items():
        for row in rows:
            if row.get("failed"):
                lines.append(f"{st:11s} {row['label']:12s} failed: curvature not positive definite")
                continue
            for r in REGIONS:
                v = row["summary"][r]
                paper = f"{v['paper_sd'][0]:9.3f}" if "paper_sd" in v else " " * 9
                mark = "*" if row["is_base"] else " "
                lines.append(f"{st:11s} {row['label'] + mark:12s} {r:8s} "
                             f"{v['sd'][0]:7.3f} ±{v['sd'][1]:5.3f} "
                             f"{v['cov95'][0]:7.3f} ±{v['cov95'][1]:5.3f} "
                             f"{v['loglik'][0]:8.3f} ±{v['loglik'][1]:5.3f} "
                             f"{v['edge_max']:6.3f} {v['gap_sd'][0]:+14.4f} "
                             f"{row['seconds_per_seed']:7.0f} {paper}")
        lines.append("")
    lines.append("* = baseline setting")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(resdir, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(resdir, "summary.json"), "w") as fh:
        json.dump({"problem": problem.description, "seeds": list(seeds), "baseline": BASE,
                   "results": results}, fh, indent=2, default=str)


def make_figure(results, problem, resdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"data": "#495057", "between": "#AE3EC9", "outside": "#E8590C"}
    studies = list(results)
    fig, axes = plt.subplots(len(studies), 2, figsize=(10, 2.6 * len(studies)), squeeze=False)
    for i, st in enumerate(studies):
        rows = [row for row in results[st] if not row.get("failed")]
        x = np.arange(len(rows))
        for j, (metric, title) in enumerate([("sd", "SSLA predictive sd"),
                                             ("cov95", "SSLA coverage of the 95% interval")]):
            ax = axes[i, j]
            for r in REGIONS:
                m = [row["summary"][r][metric][0] for row in rows]
                e = [row["summary"][r][metric][1] for row in rows]
                ax.errorbar(x, m, yerr=e, color=colours[r], marker="o", ms=4, lw=1.5,
                            capsize=3, label=r)
            base = [k for k, row in enumerate(rows) if row["is_base"]]
            for k in base:
                ax.axvline(k, color="#ADB5BD", lw=1, ls=":", zorder=0)
            if metric == "sd":
                ax.axhline(problem.noise_sd, color="#868E96", lw=1, ls="--")
            else:
                ax.axhline(0.95, color="#868E96", lw=1, ls="--")
            ax.set_xticks(x, [row["label"] for row in rows], fontsize=8)
            ax.set_xlabel(LABELS[st], fontsize=9)
            if i == 0:
                ax.set_title(title, fontsize=10)
        axes[i, 0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(resdir, "sensitivity.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="sine_two_clusters", choices=list(PROBLEMS))
    ap.add_argument("--study", nargs="+", default=list(STUDIES), choices=list(STUDIES))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=10,
                    help="seeds first-seed, first-seed+1, ...; 10 keeps them apart from Exp 2b (0-9)")
    ap.add_argument("--hidden", type=int, default=50)
    ap.add_argument("--adam-steps", type=int, default=20_000, help="MAP training steps")
    ap.add_argument("--workers", type=int, default=1, help="seeds run in parallel")
    ap.add_argument("--report-only", action="store_true",
                    help="only make the table and figure from saved refits")
    ap.add_argument("--base-prior-in", action="store_true",
                    help="use the prior in the curvature as the baseline (Algorithm 1) for all "
                         "studies; all curvature versions are saved with every refit, so this "
                         "also works with --report-only. Results go to sensitivity_prior_in/")
    args = ap.parse_args()
    if args.base_prior_in:
        BASE.update(curvature_prior=True, jitter=0.0)

    problem = PROBLEMS[args.problem]
    outdir = os.path.join(ROOT, "results", "toy", problem.name)
    resdir = os.path.join(outdir, "sensitivity_prior_in" if args.base_prior_in else "sensitivity")
    os.makedirs(resdir, exist_ok=True)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    studies = [st for st in STUDIES if st in args.study]

    if not args.report_only:
        sets = refit_sets(studies)
        print(f"{len(sets)} refit sets per seed: " +
              ", ".join(f"(n {n}, ±{s:g}, {t} steps)" for n, s, t in sets), flush=True)
        threads = max(1, (os.cpu_count() or 1) // max(1, args.workers))
        jobs = [(problem.name, sd, args.hidden, args.adam_steps, studies, outdir, threads)
                for sd in seeds]
        if args.workers > 1:
            with ProcessPoolExecutor(args.workers) as ex:
                list(ex.map(run_seed, *zip(*jobs)))
        else:
            for j in jobs:
                run_seed(*j)

    results = evaluate(problem, outdir, seeds, args.hidden, args.adam_steps, studies)
    write_report(results, problem, seeds, resdir)
    make_figure(results, problem, resdir)
    print(f"\nwrote {resdir}")


if __name__ == "__main__":
    main()
