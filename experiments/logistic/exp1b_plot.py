"""Figure for Experiment 1b (Bayesian logistic regression), from exp1b_results.npz.
Same colours as Experiment 1a (run_blr.py); linearised Laplace added in dark purple."""
import numpy as np, matplotlib
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "results" / "logistic"
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
STYLE = {
    "exact":   dict(color="#5F8FD8", lw=2.0, ls="-", label="exact"),
    "ssla":    dict(color="#311B92", lw=2.0, ls="--", label="SSLA"),
    "assla":   dict(color="#FF1493", lw=2.2, ls=":", zorder=3, label="ASSLA"),
    "plugin":  dict(color="#9E81B0", lw=2.0, ls="-", label="plug-in"),
        "laplace": dict(color="#9A09BA", lw=1.6, ls="-.", label="linearised Laplace")
}
d = np.load(OUT / "exp1b_results.npz"); xt = d["xt"]
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), dpi=230)
for a in ax: a.axvspan(-2, 2, color="#EDE7F6", alpha=0.8, lw=0)
for m in ["plugin", "exact", "laplace", "ssla", "assla"]:
    ax[0].plot(xt, d[f"example_{m}"], **STYLE[m])
ax[0].set(xlabel="$x$", ylabel=r"$p(y^*=1 \mid x^*, \mathcal{D})$", title="(a) one data set, $n=10$")
ax[0].legend(fontsize=6.5, frameon=False, loc="upper left")
ex = d["exact_n10"]
for m in ["laplace", "ssla", "assla"]:
    ax[1].plot(xt, np.abs(d[f"{m}_n10"] - ex).mean(0), **STYLE[m])
ax[1].set(xlabel="$x$", ylabel="mean $|p - p_{\\mathrm{exact}}|$", title="(b) error vs. exact, $n=10$")
fig.tight_layout(); fig.savefig(OUT / "exp1b_logistic.png", dpi=230)
print("saved", OUT / "exp1b_logistic.png")
