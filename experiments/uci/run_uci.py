"""Experiment 3: UCI regression with gap splits (Foong et al., 2019).

For one data set: one gap split per input dimension (the middle third of the points along
that dimension is the test set; see gapuq/uci.py). Per split:
    1. MAP network with learned noise level, hyperparameters by Foong et al.'s grid search
       (cached in results/uci/<data set>/map/, reused on later runs);
    2. predictive distributions of the methods at the test inputs;
    3. per test point: is y inside the 50/75/90/95% interval (coverage), log p(y)
       (held-out log-likelihood), predictive sd, squared error.
Everything is reported in the original units of y (log-likelihood: standardised value
minus log sd_y, as in Hernández-Lobato & Adams, 2015).

Every (split, method) is saved as soon as it is done, and skipped on a later run, so a run
that stops can simply be started again with the same command.

First check how long SSLA will take:
    python experiments/uci/run_uci.py --dataset yacht --timing

Then, e.g.:
    python experiments/uci/run_uci.py --dataset yacht
    python experiments/uci/run_uci.py --dataset yacht --splits 0 1          # only these dimensions
    python experiments/uci/run_uci.py --dataset boston --max-test 50       # SSLA too slow: 50 test points per split
    python experiments/uci/run_uci.py --dataset yacht --summary-only

Outputs in results/uci/<data set>/<settings>/: split_<d>/<method>.npz, summary.txt, summary.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from gapuq import uci  # noqa: E402
from gapuq.evaluate import LEVELS, score_observed  # noqa: E402
from gapuq.methods import METHODS  # noqa: E402
from gapuq.train import Posterior  # noqa: E402

DEFAULT_METHODS = ["plugin", "laplace", "assla", "ssla"]
METRICS = [f"cov{int(lv * 100)}" for lv in LEVELS] + ["loglik", "sd", "rmse"]


def get_map(dataset, dim, X, y, mapdir, progress, select="laplace"):
    """MAP network for one split (grid search + retraining), or load it from the cache."""
    path = os.path.join(mapdir, f"split_{dim}.npz")
    net = uci.MLP(n_in=X.shape[1], n_hidden=50)
    if os.path.exists(path):
        with np.load(path, allow_pickle=True) as f:
            return net, torch.as_tensor(f["theta"]), float(f["noise_sd"]), f["best"].item()
    print(f"  split {dim}: hyperparameter search (16 settings) ...", flush=True)
    t0 = time.time()
    net, theta, s, best, scores = uci.select_and_train(X, y, seed=dim, select=select,
                                                          progress=progress)
    np.savez(path, theta=theta.numpy(), noise_sd=s, best=best, scores=scores)
    print(f"  split {dim}: chose omega {best['omega']:g}, lr {best['lr']:g}, epochs "
          f"{best['epochs']}; noise sd {s:.3f} (standardised) [{time.time() - t0:.0f}s]", flush=True)
    return net, theta, s, best


def predict(method, post, theta, X_test, best, args, progress=False):
    mod = METHODS[method]
    if method in ("assla", "ssla"):
        kw = {"n_candidates": args.n_candidates, "scale": args.candidate_scale}
        if method == "ssla":
            # refits: as many networks at once as fit in about 0.5 GB for the GGNs
            P, N = post.net.n_params, len(post.y)
            batch = int(max(1, min(400, 5e8 / (8 * P * (P + N)))))
            kw.update(refit_steps=args.refit_steps, lr=best["lr"], batch=batch, progress=progress)
        return mod.predict(post, theta, X_test, **kw)
    return mod.predict(post, theta, X_test)


def run_split(dataset, dim, X_all, y_all, args, outdir, mapdir):
    tr, te = uci.gap_split(X_all, dim)
    if args.max_test and len(te) > args.max_test:          # same subset for every method
        te = np.sort(np.random.default_rng(dim).choice(te, args.max_test, replace=False))
    st = uci.Standardiser(X_all[tr], y_all[tr])
    X, y, Xt, yt = st.x(X_all[tr]), st.y(y_all[tr]), st.x(X_all[te]), st.y(y_all[te])
    net, theta, s, best = get_map(dataset, dim, X, y, mapdir, args.progress, args.select)
    post = Posterior(net, X, y, s, uci.prior_var(net, best["omega"]))
    X_test = torch.as_tensor(Xt)

    splitdir = os.path.join(outdir, f"split_{dim}")
    os.makedirs(splitdir, exist_ok=True)
    for m in args.methods:
        path = os.path.join(splitdir, f"{m}.npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        pred = predict(m, post, theta, X_test, best, args, progress=args.progress)
        sc = score_observed(pred, yt)
        res = {k: sc[k] for k in sc if k.startswith("cov")}
        res["loglik"] = sc["loglik"] - np.log(st.y_sd)          # original units
        res["sd"] = sc["sd"] * st.y_sd
        res["sq_err"] = sc["sq_err"] * st.y_sd ** 2
        res["edge_weight"] = pred.info.get("edge_weight", np.zeros(len(yt))) \
            if hasattr(pred, "info") else np.zeros(len(yt))
        res["seconds"] = time.time() - t0
        np.savez(path, test_index=te, **res)
        print(f"  split {dim}: {m:<8} log-lik {np.mean(res['loglik']):7.3f}, cov95 "
              f"{np.mean(res['cov95']):.3f}  [{res['seconds']:.0f}s]", flush=True)


def summarise(outdir, dims, methods):
    """Per method: each split's average over its test points, then mean and standard error
    over the splits (Foong et al. report mean +- standard error over splits)."""
    out = {}
    for m in methods:
        per_split = []
        for d in dims:
            path = os.path.join(outdir, f"split_{d}", f"{m}.npz")
            if not os.path.exists(path):
                continue
            with np.load(path) as f:
                row = {k: float(np.mean(f[k])) for k in f.files if k.startswith("cov")}
                row.update(loglik=float(np.mean(f["loglik"])), sd=float(np.mean(f["sd"])),
                           rmse=float(np.sqrt(np.mean(f["sq_err"]))),
                           edge_weight_max=float(np.max(f["edge_weight"])))
            per_split.append(row)
        if not per_split:
            continue
        S = len(per_split)
        out[m] = {"n_splits": S}
        for k in METRICS + ["edge_weight_max"]:
            v = np.array([r[k] for r in per_split])
            out[m][k] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(S)) if S > 1 else 0.0)
    return out


def write_summary(summary, outdir, header):
    names = {m: METHODS[m].NAME for m in summary}
    lines = [header, "mean over splits +- standard error; loglik = held-out log-likelihood "
             "(higher is better), original units", "",
             f"{'method':<20}{'splits':>7}" + "".join(f"{k:>16}" for k in METRICS)]
    for m, r in summary.items():
        lines.append(f"{names[m]:<20}{r['n_splits']:>7}" +
                     "".join(f"{r[k][0]:>9.3f} ±{r[k][1]:.3f}" for k in METRICS))
    edge = {names[m]: r["edge_weight_max"][0] for m, r in summary.items() if r["edge_weight_max"][0] > 0}
    if edge:
        lines += ["", "largest edge weight of the candidate grid (should be ~0): " +
                  ", ".join(f"{k} {v:.1e}" for k, v in edge.items())]
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(outdir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump({"header": header, "summary": summary}, f, indent=2)


def timing(dataset, X_all, y_all, args, mapdir, n_points=3):
    """Time SSLA on a few test points of the first split and extrapolate."""
    dim = args.splits[0]
    tr, te = uci.gap_split(X_all, dim)
    n_test = min(len(te), args.max_test) if args.max_test else len(te)
    st = uci.Standardiser(X_all[tr], y_all[tr])
    X, y = st.x(X_all[tr]), st.y(y_all[tr])
    net, theta, s, best = get_map(dataset, dim, X, y, mapdir, args.progress, args.select)
    post = Posterior(net, X, y, s, uci.prior_var(net, best["omega"]))
    X_test = torch.as_tensor(st.x(X_all[te[:n_points]]))
    print(f"timing SSLA on {n_points} test points ({n_points * args.n_candidates} refits) ...", flush=True)
    t0 = time.time()
    predict("ssla", post, theta, X_test, best, args, progress=True)
    per_point = (time.time() - t0) / n_points
    n_splits = len(args.splits)
    total = per_point * n_test * n_splits
    print(f"\n{dataset}: {len(y_all)} points, {X_all.shape[1]} inputs -> {n_splits} gap splits, "
          f"{n_test} test points per split" + (" (--max-test)" if args.max_test else ""))
    print(f"SSLA: {per_point:.0f} s per test point -> about {total / 3600:.1f} hours for all "
          f"splits (the other methods take seconds).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(uci.FOLDERS))
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "DropoutUncertaintyExps",
                                                       "UCI_Datasets"))
    ap.add_argument("--splits", nargs="+", type=int, help="input dimensions (default: all)")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=sorted(METHODS))
    ap.add_argument("--max-test", type=int, help="random subset of test points per split")
    ap.add_argument("--n-candidates", type=int, default=121)
    ap.add_argument("--candidate-scale", type=float, default=3.0)
    ap.add_argument("--refit-steps", type=int, default=1000)
    ap.add_argument("--select", choices=["laplace", "plugin"], default="laplace",
                    help="hyperparameters chosen by the validation log-likelihood of "
                         "linearised Laplace (Foong et al.) or of the MAP network itself")
    ap.add_argument("--timing", action="store_true", help="only time SSLA and extrapolate")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--progress", action="store_true", help="print more progress")
    args = ap.parse_args()
    if "hmc" in args.methods:
        ap.error("HMC is not part of the UCI experiment (Foong et al. did not run it there)")

    X_all, y_all = uci.load(args.dataset, args.data_dir)
    dims = list(range(X_all.shape[1]))
    args.splits = args.splits if args.splits is not None else dims
    base = os.path.join(ROOT, "results", "uci", args.dataset)
    # plugin selection keeps the original folder names (earlier results)
    sel = "" if args.select == "plugin" else f"sel{args.select}_"
    mapdir = os.path.join(base, "map" if args.select == "plugin" else f"map_sel{args.select}")
    os.makedirs(mapdir, exist_ok=True)
    tag = f"{sel}grid_n{args.n_candidates}_scale{args.candidate_scale:g}" + \
          (f"_test{args.max_test}" if args.max_test else "")
    outdir = os.path.join(base, tag)
    os.makedirs(outdir, exist_ok=True)
    print(f"{args.dataset}: {len(y_all)} points, {X_all.shape[1]} inputs; splits {args.splits}; "
          f"results in {outdir}", flush=True)

    if args.timing:
        timing(args.dataset, X_all, y_all, args, mapdir)
        return
    if not args.summary_only:
        for dim in args.splits:
            run_split(args.dataset, dim, X_all, y_all, args, outdir, mapdir)
    header = (f"{args.dataset}, gap splits (Foong et al., 2019); hyperparameters by "
              f"{args.select} validation log-lik; candidates {args.n_candidates} "
              f"over +-{args.candidate_scale:g} sd_y" + (f"; {args.max_test} test points per split"
                                                          if args.max_test else ""))
    write_summary(summarise(outdir, dims, DEFAULT_METHODS), outdir, header)


if __name__ == "__main__":
    main()
