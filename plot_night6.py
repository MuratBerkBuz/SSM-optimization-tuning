"""Night6 plots: how SSM metrics and reconstruction change with parameter tuning.

Reads runs/linux_runs/runs/{femur,tibia}_R_v6[_stageB]/trials.csv and writes PNGs to
runs/linux_runs/runs/night6_plots/:
  1_search_progress.png   score per stage-A trial (random vs TPE), running best, defaults
  2_metrics_vs_recon.png  generalization / specificity / compactness vs reconstruction error
  3_params_vs_recon.png   each searched parameter vs reconstruction error (Spearman rho)
  4_cascade.png           finalists across 128 -> 256 -> 512 -> 1024 particles vs R052/R054

Usage: python plot_night6.py [runs_dir]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs" / "linux_runs" / "runs"
OUT = RUNS / "night6_plots"
N_RANDOM = 100
# R052 / R054 settings re-run on the Linux machine (runs/*_R_manual, *_rw8_it8000_ms0)
REFERENCE = {"femur": ("R052", 1.960), "tibia": ("R054", 1.667)}

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})
SC = dict(s=30, edgecolor="white", linewidth=0.8)  # dots with a surface ring


def load(bone):
    a = pd.read_csv(RUNS / f"{bone}_R_v6" / "trials.csv")
    a = a[a.status == "ok"].copy()
    a["trial"] = a.trial.astype(int)
    b = pd.read_csv(RUNS / f"{bone}_R_v6_stageB" / "trials.csv")
    b = b[b.status == "ok"].copy()
    return a.sort_values("trial"), b


def rho(x, y):
    return pd.Series(x).astype(float).corr(pd.Series(y).astype(float), method="spearman")


def fig_progress(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (bone, (a, _)) in zip(axes, data.items()):
        rnd, tpe = a[a.trial < N_RANDOM], a[a.trial >= N_RANDOM]
        ax.scatter(rnd.trial, rnd.score, color=BLUE, label=f"random ({len(rnd)})", **SC)
        if len(tpe):
            ax.scatter(tpe.trial, tpe.score, color=ORANGE, label=f"TPE ({len(tpe)})", **SC)
        best = a.loc[a.score.idxmin()]
        ax.step(a.trial, a.score.cummin(), where="post", color=INK, lw=2,
                label=f"best so far (final {best.score:.2f} mm, trial {int(best.trial)})")
        d = a[a.trial == 0].score.iloc[0]
        ax.annotate(f"ShapeWorks defaults\n{d:.2f} mm", (0, d), xytext=(12, 22),
                    textcoords="offset points", fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        ax.set_title(f"{bone.capitalize()}: stage A, 128 particles", loc="left", color=INK)
        ax.set_xlabel("trial (order started)")
        ax.set_ylabel("LOO reconstruction error (mm)")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.3 * (hi - lo))  # room for the legend above the dots
        ax.legend(loc="upper right", fontsize=8.5)
    fig.savefig(OUT / "1_search_progress.png")
    plt.close(fig)


def fig_metrics(data):
    metrics = [("generalization_K_mm", "generalization (mm)"),
               ("specificity_K_mm", "specificity (mm)"),
               ("compactness_K", "compactness (5 modes)")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6), gridspec_kw=dict(hspace=0.45))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues_trim", plt.get_cmap("Blues")(np.linspace(0.3, 1.0, 256)))
    for r, (bone, (a, _)) in enumerate(data.items()):
        rw = a["optimize.relative_weighting"].astype(float)
        for c, (col, lab) in enumerate(metrics):
            ax = axes[r, c]
            sc = ax.scatter(a[col], a.score, c=np.log10(rw), cmap=cmap, vmin=-1, vmax=2,
                            **SC)
            ax.set_title(f"{bone.capitalize()}   Spearman ρ = {rho(a[col], a.score):+.2f}",
                         loc="left", fontsize=10, color=INK)
            ax.set_xlabel(lab + ("   (higher = better)" if "compact" in col else
                                 "   (lower = better)"), fontsize=9)
            if c == 0:
                ax.set_ylabel("LOO reconstruction error (mm)")
    cb = fig.colorbar(sc, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("relative weighting")
    ticks = [-1, 0, 1, 2]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{10**t:g}" for t in ticks])
    fig.suptitle("Better model metrics go with worse reconstruction (stage A, 128 particles)",
                 x=0.06, ha="left", color=INK, fontsize=11.5)
    fig.savefig(OUT / "2_metrics_vs_recon.png")
    plt.close(fig)


def fig_params(data):
    params = [("optimize.relative_weighting", "relative weighting", True),
              ("optimize.initial_relative_weighting", "initial relative weighting", True),
              ("optimize.starting_regularization_frac", "start regularization (× λ_max)", True),
              ("optimize.regularization_ratio", "start / end regularization", True),
              ("optimize.iterations_per_split", "iterations per split", False),
              ("optimize.optimization_iterations", "optimization iterations", False)]
    fig, axes = plt.subplots(2, 6, figsize=(17, 6), sharey="row")
    for r, (bone, (a, _)) in enumerate(data.items()):
        lm = a["optimize.use_landmarks"].astype(str) == "True"
        for c, (col, lab, logx) in enumerate(params):
            ax = axes[r, c]
            x = a[col].astype(float)
            ax.scatter(x[~lm], a.score[~lm], color=BLUE, label="no landmark particles", **SC)
            ax.scatter(x[lm], a.score[lm], color=ORANGE, label="landmark particles", **SC)
            if logx:
                ax.set_xscale("log")
            ax.set_title(f"ρ = {rho(x, a.score):+.2f}", loc="left", fontsize=10,
                         color=INK, fontweight="bold" if abs(rho(x, a.score)) > 0.5 else None)
            ax.set_xlabel(lab, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{bone.capitalize()}\nLOO reconstruction error (mm)")
    axes[0, -1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Only relative weighting matters (stage A, 128 particles; Spearman ρ with error)",
                 x=0.06, ha="left", color=INK, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "3_params_vs_recon.png")
    plt.close(fig)


def fig_cascade(data):
    P = [128, 256, 512, 1024]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (bone, (a, b)) in zip(axes, data.items()):
        b = b.copy()
        b["sa"] = b.stage_a_trial.astype(int)
        b["P"] = b.particles.astype(int)
        winner = b[b.P == 1024].sa.iloc[0]
        for t, g in b.groupby("sa"):
            sa_score = a[a.trial == t].score.iloc[0]
            xs = [128] + g.P.tolist()
            ys = [sa_score] + g.score.tolist()
            hi = t == winner
            ax.plot(xs, ys, color=ORANGE if hi else BLUE, lw=2 if hi else 1.2,
                    alpha=1 if hi else 0.45, marker="o", ms=6 if hi else 4,
                    mec="white", mew=0.8, zorder=3 if hi else 2)
            if hi:
                ax.annotate(f"trial {t}", (xs[-1], ys[-1]), xytext=(6, 0),
                            textcoords="offset points", fontsize=8.5, va="center", color=INK)
        name, ref = REFERENCE[bone]
        ax.axhline(ref, color=INK, lw=1.2, ls="--")
        ax.text(1480, ref, f"{name} {ref:.3f}", fontsize=8.5, ha="right", va="bottom", color=INK)
        best = b.loc[b.score.idxmin()]
        ax.set_xscale("log", base=2)
        ax.set_xticks(P)
        ax.set_xticklabels([str(p) for p in P])
        ax.set_xlim(110, 1500)
        ax.set_xlabel("particles")
        ax.set_ylabel("LOO reconstruction error (mm)")
        ax.set_title(f"{bone.capitalize()}: top 12 → 5 → 1   (best {best.score:.3f} mm, "
                     f"trial {int(best.sa)} at {int(best.P)})", loc="left", color=INK, fontsize=10.5)
    axes[0].plot([], [], color=BLUE, marker="o", ms=4, label="finalist")
    axes[0].plot([], [], color=ORANGE, lw=2, marker="o", label="sent to 1024")
    axes[0].plot([], [], color=INK, ls="--", label="current model (re-run)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.savefig(OUT / "4_cascade.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    data = {bone: load(bone) for bone in ("femur", "tibia")}
    fig_progress(data)
    fig_metrics(data)
    fig_params(data)
    fig_cascade(data)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
