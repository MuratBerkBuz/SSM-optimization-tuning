"""
Preoperative landmark study: how good is the reconstruction when only the landmarks that can be
reached before surgery (palpation through the skin, or kinematics) are available?

Landmark sets (Murat's preoperative definitions):
  femur  preop     ME, LE (palpable), FHC (kinematic: functional hip centre)
         preop_GT  + GT (under thick soft tissue -> unreliable)
  tibia  preop     MM, MC, TT (palpable)
         preop_LC  + LC (only the tip is reachable, close to the fibula -> unreliable)
  all    every landmark, exact (the CT reference, as in the earlier tests)

Every bone is reconstructed by a model that never saw it (fold models of a finished k-fold run),
with the usual method (rigid pose + shape fit to the landmarks, TPS warp, surface distance to the
groomed true bone). Noise = landmark placement error, isotropic Gaussian, given as 3D RMS sigma.
The same random draws are used in every experiment (paired comparisons).

Experiments, each at every lambda in --lambdas (few landmarks may need a stronger prior):
  exact       each set with the landmarks at their CT positions (best case for palpation)
  uniform     each set with the same sigma on every landmark (--sigmas): how precise must
              the landmarks be
  realistic   preop with sigma by kind (--sigma-palpable, --sigma-kinematic)
  extra       preop + GT/LC: the preop landmarks with realistic sigma, the extra landmark with
              sigma --sigmas-extra (0 = perfect ... large = unpredictable). Fit with uniform weights and
              with inverse-variance weights (w_k = 1/sigma_k^2): when does adding GT/LC stop helping?

Runs per fold (--fold i) so a batch can run the folds in parallel; --summarize merges them.

  python preop_landmarks.py --config configs/femur.json --kfold f10_rw8_it8000_ms0_P512 --fold 0
  python preop_landmarks.py --config configs/femur.json --kfold f10_rw8_it8000_ms0_P512 --summarize
  python preop_landmarks.py --config configs/tibiamix.json --kfold defaults_P512_R054 --quick

Output: runs/<bone>_preop/<kfold label>/  rows_fold<i>.csv, summary.txt, lambda.png, extra.png
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")      # several folds run side by side

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import recon_eval  # noqa: E402
from external_test import bone_of  # noqa: E402
from landmark_study import kfold_cases, landmark_names  # noqa: E402
from run_param_search import load_config  # noqa: E402

PREOP = {"femur": {"preop": ["ME", "LE", "FHC"], "extra": "GT"},
         "tibia": {"preop": ["MM", "MC", "TT"], "extra": "LC"}}
KIND = {"ME": "palpable", "LE": "palpable", "FHC": "kinematic", "MM": "palpable", "MC": "palpable",
        "TT": "palpable"}


def group_of(name: str) -> str:
    """Data source of a bone (only the mixed tibia set has two)."""
    if "cortical" in name:
        return "Keast"
    if name.endswith("_Tibia_R"):
        return "VSD"
    return "all"


def sets_for(bone: str, names: list[str]) -> tuple[dict, str]:
    p = PREOP["femur" if bone.startswith("femur") else "tibia"]
    extra = p["extra"]
    idx = lambda ls: [names.index(n) for n in ls]
    return {"all": list(range(len(names))), "preop": idx(p["preop"]),
            f"preop_{extra}": idx(p["preop"] + [extra])}, extra


def run_fold(case, names, sets, extra, a, out_csv: Path) -> None:
    K = len(names)
    k_extra = names.index(extra)
    sig_real = np.zeros(K)
    for k, n in enumerate(names):
        if n in KIND:
            sig_real[k] = a.sigma_palpable if KIND[n] == "palpable" else a.sigma_kinematic
    s_preop, s_extra = sets["preop"], sets[f"preop_{extra}"]
    rows, t0 = [], time.time()
    for t in case.targets:
        L, grp = t["landmarks"], group_of(t["name"])
        rng = np.random.default_rng(zlib.crc32(t["name"].encode()))
        Z = rng.standard_normal((a.reps, K, 3)) / np.sqrt(3.0)          # unit 3D RMS per landmark

        def add(exp, set_name, keep, sigma, rep, lm, w=None, wname="uniform", sigma_extra=""):
            for lam in a.lambdas:
                rows.append({"fold": case.tag, "bone": t["name"], "group": grp, "experiment": exp,
                             "set": set_name, "sigma_mm": sigma, "sigma_extra_mm": sigma_extra,
                             "weights": wname, "rep": rep, "lam": lam,
                             "surf_mean_mm": case.error(t, lm, lam, w=w, keep=keep)})

        for sn, keep in sets.items():
            add("exact", sn, keep, 0, 0, L)
        for r in range(a.reps):
            for s in a.sigmas:
                for sn, keep in sets.items():
                    add("uniform", sn, keep, s, r, L + Z[r] * s)
            add("realistic", "preop", s_preop, "real", r, L + Z[r] * sig_real[:, None])
            for se in a.sigmas_extra:
                sig = sig_real.copy()
                sig[k_extra] = se
                lm = L + Z[r] * sig[:, None]
                add("extra", f"preop_{extra}", s_extra, "real", r, lm, sigma_extra=se)
                if se > 0:
                    w = np.ones(K)
                    w[s_extra] = 1.0 / sig[s_extra] ** 2
                    add("extra", f"preop_{extra}", s_extra, "real", r, lm, w=w, wname="inverse_variance",
                        sigma_extra=se)
        print(f"  {t['name']}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


# --------------------------------------------------------------------------- summary
def summarize(out: Path, extra: str) -> None:
    import pandas as pd
    files = sorted(out.glob("rows_fold*.csv"))
    if not files:
        raise SystemExit(f"no rows_fold*.csv in {out}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["sigma_extra_mm"] = df["sigma_extra_mm"].fillna("")
    lines: list[str] = []
    say = lambda s="": (print(s), lines.append(s))
    lams = sorted(df.lam.unique())
    ex_set = f"preop_{extra}"
    groups = ["all"] if set(df.group) == {"all"} else ["all"] + sorted(set(df.group))
    say(f"{out.name}: {df.bone.nunique()} bones from {len(files)} folds; lambdas {', '.join(f'{l:g}' for l in lams)}")
    say("errors = mean surface distance (mm); per bone first averaged over the noise draws")
    say("best lambda is chosen on these same bones (descriptive)")

    def per_bone(d):
        return d.groupby("bone").surf_mean_mm.mean()

    def sel(g):
        return df if g == "all" else df[df.group == g]

    def ci(diff):
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        return f"{diff.mean():+.3f} [{diff.mean() - 1.96 * se:+.3f}, {diff.mean() + 1.96 * se:+.3f}]"

    for g in groups:
        d = sel(g)
        say(f"\n==================== bones: {g} (n={d.bone.nunique()}) ====================")
        # 1. exact
        say("\n1. exact landmarks (CT positions), by lambda")
        say("   set        " + "".join(f"{l:>8g}" for l in lams) + "   best")
        best_lam = {}
        for sn in ["all", "preop", ex_set]:
            v = [per_bone(d[(d.experiment == "exact") & (d.set == sn) & (d.lam == l)]).mean() for l in lams]
            best_lam[sn] = lams[int(np.argmin(v))]
            say(f"   {sn:10s} " + "".join(f"{x:8.3f}" for x in v) + f"   lambda {best_lam[sn]:g}")
        # 2. uniform noise
        say("\n2. same sigma on every landmark (3D RMS), error at the best lambda for that sigma (lambda)")
        sig = sorted(d[d.experiment == "uniform"].sigma_mm.astype(float).unique())
        say("   set        " + "".join(f"  s={s:<5g}      " for s in [0.0] + sig))
        for sn in ["all", "preop", ex_set]:
            cells = []
            for s in [0.0] + sig:
                e = "exact" if s == 0 else "uniform"
                dd = d[(d.experiment == e) & (d.set == sn)]
                if s:
                    dd = dd[dd.sigma_mm.astype(float) == s]
                v = {l: per_bone(dd[dd.lam == l]).mean() for l in lams}
                lb = min(v, key=v.get)
                cells.append(f"  {v[lb]:6.3f} ({lb:<4g})")
            say(f"   {sn:10s} " + "".join(cells))
        # 3. realistic preop
        dr = d[d.experiment == "realistic"]
        v = {l: per_bone(dr[dr.lam == l]).mean() for l in lams}
        lb = min(v, key=v.get)
        say(f"\n3. preop with realistic sigma: " + ", ".join(f"lambda {l:g} {v[l]:.3f}" for l in lams))
        say(f"   best lambda {lb:g}: {v[lb]:.3f} mm")
        ref_all = per_bone(d[(d.experiment == "exact") & (d.set == "all") & (d.lam == best_lam["all"])])
        pr = per_bone(dr[dr.lam == lb])
        say(f"   vs all landmarks exact ({ref_all.mean():.3f}): {ci(pr - ref_all.loc[pr.index])}")
        # 4. extra landmark
        say(f"\n4. preop + {extra} (preop landmarks with realistic sigma, {extra} with sigma_extra), "
            f"difference to preop alone (same draws), each at its best lambda")
        say("   sigma_extra  weights            error   lambda   vs preop [95% CI]      bones better")
        de = d[d.experiment == "extra"]
        rows_plot = []
        for se in sorted(de.sigma_extra_mm.astype(float).unique()):
            for wn in ["uniform", "inverse_variance"]:
                dd = de[(de.sigma_extra_mm.astype(float) == se) & (de.weights == wn)]
                if dd.empty:
                    continue
                v = {l: per_bone(dd[dd.lam == l]).mean() for l in lams}
                lbe = min(v, key=v.get)
                pe = per_bone(dd[dd.lam == lbe])
                diff = pe - pr.loc[pe.index]
                say(f"   {se:8g}     {wn:17s} {v[lbe]:7.3f}   {lbe:<6g}   {ci(diff)}   "
                    f"{int((diff < 0).sum())}/{len(diff)}")
                rows_plot.append((se, wn, v[lbe]))
        if g == "all":
            plots(out, d, lams, ex_set, v_real=pr.mean(), rows_plot=rows_plot, extra=extra)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwritten: {out / 'summary.txt'}")


def plots(out, d, lams, ex_set, v_real, rows_plot, extra) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for sn, col in (("all", "#444444"), ("preop", "#1f5fbf"), (ex_set, "#8cc8ff")):
        v = [d[(d.experiment == "exact") & (d.set == sn) & (d.lam == l)].groupby("bone").surf_mean_mm.mean().mean()
             for l in lams]
        ax.plot(lams, v, marker="o", color=col, label=f"{sn}, exact")
    v = [d[(d.experiment == "realistic") & (d.lam == l)].groupby("bone").surf_mean_mm.mean().mean() for l in lams]
    ax.plot(lams, v, marker="s", ls="--", color="#1f5fbf", label="preop, realistic noise")
    ax.set_xscale("log")
    ax.set_xlabel("lambda (shape regularization)")
    ax.set_ylabel("mean surface distance (mm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "lambda.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for wn, col in (("uniform", "#8cc8ff"), ("inverse_variance", "#1f5fbf")):
        pts = sorted((s, e) for s, w, e in rows_plot if w == wn)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=col, label=f"preop + {extra}, {wn}")
    ax.axhline(v_real, color="k", ls="--", lw=1, label="preop only")
    ax.set_xlabel(f"placement error of {extra}, 3D RMS (mm)")
    ax.set_ylabel("mean surface distance (mm), best lambda")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "extra.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--kfold", required=True, help="label of a finished k-fold run")
    ap.add_argument("--fold", type=int, help="run one fold")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--runs-dir", type=Path, help="other runs folder (default: output_dir of the config)")
    ap.add_argument("--lambdas", nargs="+", type=float, default=[0.3, 1, 3, 10, 30, 100, 300])
    ap.add_argument("--sigmas", nargs="+", type=float, default=[2.5, 5, 7.5, 10])
    ap.add_argument("--sigma-palpable", type=float, default=5.0)
    ap.add_argument("--sigma-kinematic", type=float, default=5.0)
    ap.add_argument("--sigmas-extra", nargs="+", type=float, default=[0, 5, 10, 15, 20])
    ap.add_argument("--reps", type=int, default=10, help="noise draws per bone")
    ap.add_argument("--quick", action="store_true", help="smoke test: fold 0, 2 bones, 2 draws")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.runs_dir:
        cfg["output_dir"] = str(a.runs_dir.resolve())
    bone = bone_of(cfg)
    names = landmark_names(cfg)
    sets, extra = sets_for(bone, names)
    out = (Path(cfg["_config_dir"]) / cfg["output_dir"]).resolve() / f"{bone}_preop" / (
        a.kfold + ("_quick" if a.quick else ""))
    if a.summarize:
        summarize(out, extra)
        return 0
    rc = recon_eval.settings(cfg.get("reconstruction", {}), Path(cfg["_config_dir"]))
    cases = kfold_cases(cfg, a.kfold, rc)
    folds = [a.fold] if a.fold is not None else range(len(cases))
    if a.quick:
        folds, a.reps, a.sigmas, a.sigmas_extra = [0], 2, [5], [0, 10]
        cases[0].targets = cases[0].targets[:2]
    print(f"{bone}: sets " + "; ".join(f"{k} = {' '.join(names[i] for i in v)}" for k, v in sets.items()), flush=True)
    for i in folds:
        print(f"fold {i}: {len(cases[i].targets)} bones", flush=True)
        run_fold(cases[i], names, sets, extra, a, out / f"rows_fold{i}.csv")
    if a.quick or a.fold is None:
        summarize(out, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
