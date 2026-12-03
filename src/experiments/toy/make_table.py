"""LaTeX results table for the toy experiment, from a finished run's summary.json.

One block of rows per region (data / between / outside), one row per method. Columns:
predictive sd, coverage of the central 50/75/90/95% intervals, held-out log-likelihood.
Every entry is the mean over the seeds, with the sd over the seeds after the +- (2 decimals; log-lik. also 2, to fit
the page).
Nothing is recomputed; the numbers are exactly those in summary.json.

    python experiments/toy/make_table.py
    python experiments/toy/make_table.py --folder results/toy/sine_two_clusters/grid_n121_scale3_seeds10
    python experiments/toy/make_table.py --abs-err      # also a column |mean - f(x)|

Writes table.tex into the same folder (needs \\usepackage{booktabs} in the report).
"""
import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT = os.path.join(ROOT, "results", "toy", "sine_two_clusters", "grid_n121_scale3_seeds10")

NAMES = {"plugin": "Plug-in", "laplace": "Lin.\\ Laplace", "assla": "ASSLA",
         "ssla": "SSLA", "hmc": "HMC"}
REGIONS = {"data": "Inside the data clusters", "between": "Between the clusters",
           "outside": "Outside the data"}


def cell(mean, sd, d=3):
    return f"${mean:.{d}f}$\\,{{\\scriptsize$\\pm${sd:.2f}}}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=DEFAULT, help="results folder containing summary.json")
    ap.add_argument("--abs-err", action="store_true", help="add a column |mean - f(x)|")
    args = ap.parse_args()

    with open(os.path.join(args.folder, "summary.json")) as fh:
        summary = json.load(fh)["summary"]
    methods = [m for m in NAMES if m in summary]

    cols = [("sd", "sd"), ("cov50", "50\\%"), ("cov75", "75\\%"), ("cov90", "90\\%"),
            ("cov95", "95\\%"), ("loglik", "Log-lik.")]
    if args.abs_err:
        cols.append(("abs_err", "$|\\text{mean}-f|$"))
    n = len(cols) + 1

    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l" + "r" * len(cols) + "}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{Coverage of central interval} & " + " & " * (len(cols) - 6) + "\\\\",
        "\\cmidrule(lr){3-6}",
        "Method & " + " & ".join(h for _, h in cols) + " \\\\",
        "\\midrule",
    ]
    for i, (region, title) in enumerate(REGIONS.items()):
        if i:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{{n}}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for m in methods:
            vals = summary[m][region]
            lines.append(NAMES[m] + " & " + " & ".join(cell(*vals[k], d=2 if k == "loglik" else 3) for k, _ in cols) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Toy problem: predictive standard deviation, coverage of the central "
        "predictive intervals at nominal levels 50--95\\%, and held-out log-likelihood "
        "(higher is better), per region. Lin.\\ Laplace: linearised Laplace. Mean over 10 data sets, $\\pm$ standard deviation "
        "over data sets.}",
        "\\label{tab:toy-results}",
        "\\end{table}",
    ]
    path = os.path.join(args.folder, "table.tex")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
