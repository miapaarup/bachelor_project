"""Calibration figure for the toy experiment, from a finished run's summary.json.

For every region (data / between / outside): the nominal level of the central predictive
interval (50, 75, 90, 95%) against its actual coverage, averaged over the seeds (error
bars: sd over seeds). A calibrated method lies on the diagonal; below it means intervals
that are too narrow (overconfident), above it too wide.

    python experiments/toy/plot_calibration.py
    python experiments/toy/plot_calibration.py --folder results/toy/sine_two_clusters/grid_n121_scale3_seeds10

Writes calibration.png (and .pdf) into the same folder. Nothing is recomputed.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT = os.path.join(ROOT, "results", "toy", "sine_two_clusters", "grid_n121_scale3_seeds10")

# same colours and names as run_toy.py
COLOURS = {"plugin": "#E8590C", "laplace": "#1C7ED6", "assla": "#2B8A3E", "ssla": "#AE3EC9",
           "hmc": "#212529"}
NAMES = {"plugin": "plug-in", "laplace": "linearised Laplace", "assla": "ASSLA", "ssla": "SSLA",
         "hmc": "HMC"}
MARKERS = {"plugin": "o", "laplace": "s", "assla": "^", "ssla": "D", "hmc": "v"}
LEVELS = [(0.50, "cov50"), (0.75, "cov75"), (0.90, "cov90"), (0.95, "cov95")]
REGIONS = ("data", "between", "outside")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=DEFAULT, help="results folder containing summary.json")
    args = ap.parse_args()

    with open(os.path.join(args.folder, "summary.json")) as fh:
        summary = json.load(fh)["summary"]
    methods = [m for m in COLOURS if m in summary]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    nominal = [lv for lv, _ in LEVELS]
    for ax, region in zip(axes, REGIONS):
        ax.plot([0, 1], [0, 1], color="#868E96", lw=1, ls="--", label="calibrated")
        for i, m in enumerate(methods):
            vals = summary[m][region]
            mean = [vals[k][0] for _, k in LEVELS]
            sd = [vals[k][1] for _, k in LEVELS]
            # small horizontal offsets so overlapping methods stay visible
            x = [lv + (i - (len(methods) - 1) / 2) * 0.006 for lv in nominal]
            ax.errorbar(x, mean, yerr=sd, color=COLOURS[m], marker=MARKERS[m], ms=5, lw=1.5,
                        capsize=2, label=NAMES[m])
        ax.set(title=region, xlabel="nominal level of the interval", xlim=(0.45, 1.0),
               ylim=(0, 1.02), xticks=nominal)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("actual coverage (mean ± sd over seeds)")
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.folder, f"calibration.{ext}"), dpi=200)
    print(f"wrote {os.path.join(args.folder, 'calibration.png')}")


if __name__ == "__main__":
    main()
