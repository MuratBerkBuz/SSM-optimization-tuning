"""
Landmark study: how sensitive is the reconstruction to the landmarks, which landmarks matter,
and does weighting the landmarks help?

All experiments use models that never saw the test bones:
  --kfold <label>   the fold models of a finished kfold_eval.py run (each bone reconstructed by the
                    fold model that held it out), e.g. f10_rw8_it8000_ms0_P512
  --model <spec> --external
                    one full model + the external test bones (tibia VSD), e.g. t10_rw8_it8000_ms0

Experiments (reconstruction method as in recon_eval.reconstruct_new: rigid pose + shape fit to the
landmarks, TPS warp, surface distance to the true mesh):
  1. noise       random landmark placement error, 3D RMS sigma in --sigmas mm (isotropic Gaussian,
                 --reps draws per bone), at every lambda of the config -> how precisely landmarks
                 must be placed, and which lambda is robust,
  2. drop_one    leave out one landmark at a time -> importance of each landmark,
  3. backward    greedy backward elimination: repeatedly remove the landmark whose removal hurts
                 least, down to 3 landmarks -> ranking and how many landmarks are needed
                 (descriptive: the order is chosen on the same bones it is reported for),
  4. weighting   weighted fit  min sum_k w_k ||L_k x - l_k||^2 + lambda * b' Lambda^-1 b
                 (weighted Kabsch pose too), weights normalized to mean 1, three schemes:
                   uniform      all 1 (the standard method),
                   reliability  1 / sigma_k^2, sigma_k = how consistently landmark k sits relative
                                to its surrounding particles in the TRAINING bones (placement
                                consistency; cf. inverse-variance weighting),
                   learned      weights that minimize the particle error of an inner leave-one-out
                                on the TRAINING bones of each model (test bones never used),
                 each evaluated without noise and with sigma = --weight-sigma noise.

  python landmark_study.py --config configs/femur.json --kfold f10_rw8_it8000_ms0_P512
  python landmark_study.py --config configs/tibia.json --model t10_rw8_it8000_ms0 --external
  python landmark_study.py --config configs/tibia.json --kfold t10_rw8_it8000_ms0_P512 --quick

Output: runs/<bone>_landmarks/<label>/  noise.csv, drop_one.csv, backward.csv, weighting.csv,
weights.csv, summary.txt, noise.png, drop_one.png, weights.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import recon_eval  # noqa: E402
import sw_pipeline as pipe  # noqa: E402
from external_test import bone_of, groom_test_set  # noqa: E402
from run_param_search import load_config  # noqa: E402
from run_variant import resolve_trial  # noqa: E402


# --------------------------------------------------------------------------- weighted fit
def wkabsch(src: np.ndarray, dst: np.ndarray, w: np.ndarray, scale: bool = False) -> np.ndarray:
    """4x4 transform minimizing sum_k w_k ||s R src_k + t - dst_k||^2."""
    w = w / w.sum()
    cs, cd = w @ src, w @ dst
    H = (src - cs).T @ ((dst - cd) * w[:, None])
    U, sv, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = float(np.sum(sv * np.diag(D)) / np.sum(w[:, None] * (src - cs) ** 2)) if scale else 1.0
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = cd - s * R @ cs
    return T


class LandmarkModel:
    """PCA model + landmark operator in the form needed for fast weighted fits."""

    def __init__(self, w5, shapes: np.ndarray, lm_world: np.ndarray, neighbors: int, n_modes=None):
        self.model = w5.model.ShapeModel.from_particles(shapes, n_modes=n_modes)
        self.sel = w5.model.landmark_weights(shapes, lm_world, neighbors)            # (K, N)
        m = self.model
        P3 = m.modes.reshape(m.n_particles, 3, m.n_modes)
        self.A = np.einsum("kn,ncm->kcm", self.sel, P3)                              # (K, 3, M)
        self.lm_mean = self.sel @ m.mean.reshape(-1, 3)                              # (K, 3)
        self.reg = np.sqrt(1.0 / m.eigenvalues)
        # placement consistency of each landmark relative to its particles (training bones)
        res = np.linalg.norm(np.einsum("kn,snc->skc", self.sel, shapes) - lm_world, axis=-1)  # (S, K)
        self.lm_sd = np.sqrt((res ** 2).mean(0))

    def fit(self, lm: np.ndarray, lam: float, align: str, w=None, keep=None, n_iter: int = 100,
            tol: float = 1e-7):
        keep = np.arange(lm.shape[0]) if keep is None else np.asarray(keep)
        w = np.ones(len(keep)) if w is None else np.asarray(w, float)[keep]
        w = w / w.mean()
        lm = lm[keep]
        A = (self.A[keep] * np.sqrt(w)[:, None, None]).reshape(-1, self.A.shape[2])
        Ar = np.vstack([A, np.diag(np.sqrt(lam) * self.reg)]) if lam > 0 else A
        mean_k = self.lm_mean[keep]

        def solve(tgt):
            r = ((tgt - mean_k) * np.sqrt(w)[:, None]).ravel()
            if lam > 0:
                r = np.concatenate([r, np.zeros(self.A.shape[2])])
            return np.linalg.lstsq(Ar, r, rcond=None)[0]

        T = np.eye(4)
        if align != "none":
            scale = align == "similarity"
            T = wkabsch(lm, mean_k, w, scale)
            for _ in range(n_iter):
                b = solve(lm @ T[:3, :3].T + T[:3, 3])
                T_new = wkabsch(lm, mean_k + np.einsum("kcm,m->kc", self.A[keep], b), w, scale)
                done = np.abs(T_new - T).max() < tol
                T = T_new
                if done:
                    break
        b = solve(lm @ T[:3, :3].T + T[:3, 3])
        return self.model.reconstruct(b), T


# --------------------------------------------------------------------------- one model + its test bones
class Case:
    def __init__(self, proj_file: Path, targets: list[dict], rc: dict, tag: str):
        self.w5 = recon_eval.wp5(rc["code_dir"])
        self.tag = tag
        subjects, shapes, lm_world = recon_eval.load_training_model(proj_file, rc["code_dir"])
        self.shapes, self.lm_world = shapes, lm_world
        self.align = self.w5.io.default_align(subjects) if rc["align"] == "auto" else rc["align"]
        self.n_modes, self.neighbors = rc.get("n_modes"), int(rc["neighbors"])
        self.lmodel = LandmarkModel(self.w5, shapes, lm_world, self.neighbors, self.n_modes)
        m = self.lmodel.model
        self.ref = int(np.argmin([np.linalg.norm(x - m.mean) for x in shapes]))
        self.ref_mesh = self.w5.mesh.read_vtk(subjects[self.ref].groomed).transformed(subjects[self.ref].local_to_world)
        self.targets = targets
        self._true = {}

    def true_mesh(self, t):
        if t["name"] not in self._true:
            self._true[t["name"]] = self.w5.mesh.read_mesh(t["mesh"])
        return self._true[t["name"]]

    def error(self, t, lm, lam, w=None, keep=None) -> float:
        parts, T = self.lmodel.fit(lm, lam, self.align, w, keep)
        mesh = self.w5.mesh.warp_mesh(self.ref_mesh, self.shapes[self.ref], parts).transformed(np.linalg.inv(T))
        return float(self.w5.mesh.surface_distance_metrics(mesh, self.true_mesh(t))["surf_mean"])

    def learned_weights(self, lam: float, max_evals: int, l2: float = 0.01) -> np.ndarray:
        """Weights minimizing the mean particle error of an inner LOO over the training bones."""
        from scipy.optimize import minimize
        S, K = self.lm_world.shape[:2]
        inner = []
        for j in range(S):
            tr = [i for i in range(S) if i != j]
            inner.append(LandmarkModel(self.w5, self.shapes[tr], self.lm_world[tr], self.neighbors, self.n_modes))

        def loss(theta):
            w = np.exp(theta - theta.mean())
            e = [np.linalg.norm(inner[j].fit(self.lm_world[j], lam, self.align, w)[0] - self.shapes[j], axis=1).mean()
                 for j in range(S)]
            return float(np.mean(e)) + l2 * float(np.sum((theta - theta.mean()) ** 2))

        res = minimize(loss, np.zeros(K), method="Powell",
                       options={"maxfev": max_evals, "xtol": 1e-2, "ftol": 1e-4})
        w = np.exp(res.x - res.x.mean())
        return w / w.mean()


# --------------------------------------------------------------------------- cases from runs/
def landmark_names(cfg: dict) -> list[str]:
    f = Path(cfg["_config_dir"]) / cfg["source_dir"] / "landmark_names.txt"
    return [l.split(":")[0].strip() for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def kfold_cases(cfg: dict, label: str, rc: dict) -> list[Case]:
    kdir = (Path(cfg["_config_dir"]) / cfg["output_dir"]).resolve() / f"{bone_of(cfg)}_kfold"
    cand = json.loads((kdir / label / "candidate.json").read_text())
    gfile = next((kdir / "groom_cache").glob("groom_*/groom.swproj"))
    subj = {r["name"]: r for r in json.loads(gfile.read_text(encoding="utf-8"))["data"]}
    cases = []
    for i, held in enumerate(cand["folds"]):
        fdir = kdir / label / f"fold{i}"
        targets = [{"name": n,
                    "landmarks": np.loadtxt(gfile.parent / subj[n]["landmarks_file_1"].replace("\\", "/"), ndmin=2)[:, :3],
                    "mesh": (gfile.parent / subj[n]["groomed_1"].replace("\\", "/")).resolve()} for n in held]
        cases.append(Case(pipe.project_file(fdir), targets, rc, f"fold{i}"))
    return cases


def external_cases(cfg: dict, spec: str, rc: dict) -> list[Case]:
    test_dir = (Path(cfg["_config_dir"]) / cfg.get("external_test", {}).get("dir", "")).resolve()
    targets = groom_test_set(cfg, test_dir, (Path(cfg["_config_dir"]) / cfg["output_dir"]).resolve()
                             / f"{bone_of(cfg)}_external")
    return [Case(pipe.project_file(resolve_trial(cfg, spec)), targets, rc, "external")]


# --------------------------------------------------------------------------- experiments
def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def noise_draw(rng, shape, sigma):
    return rng.normal(0.0, sigma / np.sqrt(3.0), shape)     # 3D RMS displacement = sigma


def run_study(cases: list[Case], names: list[str], out: Path, lambdas: list[float], lam0: float,
              sigmas: list[float], reps: int, weight_sigma: float, max_evals: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    K = cases[0].lm_world.shape[1]
    names = names if len(names) == K else [f"L{k}" for k in range(K)]
    log = open(out / "summary.txt", "w", encoding="utf-8")

    def say(msg=""):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    allt = [(c, t) for c in cases for t in c.targets]
    say(f"{len(allt)} test bones in {len(cases)} model(s), {K} landmarks: {', '.join(names)}; align {cases[0].align}")
    t0 = time.time()

    # 1. noise --------------------------------------------------------------------------
    rows = []
    for c, t in allt:
        rng = np.random.default_rng(zlib.crc32(t["name"].encode()))
        for s in sigmas:
            for r in range(1 if s == 0 else reps):
                lm = t["landmarks"] + (noise_draw(rng, t["landmarks"].shape, s) if s > 0 else 0)
                for lam in lambdas:
                    rows.append({"model": c.tag, "bone": t["name"], "sigma_mm": s, "rep": r, "lam": lam,
                                 "surf_mean_mm": c.error(t, lm, lam)})
    write_csv(out / "noise.csv", rows)
    say(f"\n1. landmark noise (3D RMS sigma), mean surface distance (mm) over bones and draws  [{(time.time() - t0) / 60:.1f} min]")
    say("   sigma " + "".join(f"  lambda {l:<6g}" for l in lambdas))
    noise_tab = {}
    for s in sigmas:
        v = [np.mean([r["surf_mean_mm"] for r in rows if r["sigma_mm"] == s and r["lam"] == l]) for l in lambdas]
        noise_tab[s] = v
        say(f"   {s:5g} " + "".join(f"  {x:12.3f}" for x in v))

    # 2. drop one ------------------------------------------------------------------------
    base = {(c.tag, t["name"]): c.error(t, t["landmarks"], lam0) for c, t in allt}
    rows = []
    for k in range(K):
        keep = [i for i in range(K) if i != k]
        for c, t in allt:
            e = c.error(t, t["landmarks"], lam0, keep=keep)
            rows.append({"model": c.tag, "bone": t["name"], "dropped": names[k], "surf_mean_mm": e,
                         "increase_mm": e - base[(c.tag, t["name"])]})
    write_csv(out / "drop_one.csv", rows)
    say(f"\n2. leave one landmark out (lambda {lam0:g}); all landmarks: {np.mean(list(base.values())):.3f} mm"
        f"  [{(time.time() - t0) / 60:.1f} min]")
    say("   dropped     mean     increase  95% CI              bones worse")
    drop_tab = []
    for k in range(K):
        d = np.array([r["increase_mm"] for r in rows if r["dropped"] == names[k]])
        se = d.std(ddof=1) / np.sqrt(len(d))
        drop_tab.append((names[k], d.mean()))
        say(f"   {names[k]:8s} {np.mean([r['surf_mean_mm'] for r in rows if r['dropped'] == names[k]]):8.3f}  "
            f"{d.mean():+8.3f}  [{d.mean() - 1.96 * se:+.3f}, {d.mean() + 1.96 * se:+.3f}]  {int((d > 0).sum())}/{len(d)}")

    # 3. backward elimination ------------------------------------------------------------
    rows, keep = [], list(range(K))
    rows.append({"step": 0, "removed": "", "n_landmarks": K, "remaining": " ".join(names[i] for i in keep),
                 "mean_surf_mm": float(np.mean(list(base.values())))})
    while len(keep) > 3:
        trial = {}
        for k in keep:
            kk = [i for i in keep if i != k]
            trial[k] = float(np.mean([c.error(t, t["landmarks"], lam0, keep=kk) for c, t in allt]))
        k = min(trial, key=trial.get)
        keep.remove(k)
        rows.append({"step": len(rows), "removed": names[k], "n_landmarks": len(keep),
                     "remaining": " ".join(names[i] for i in keep), "mean_surf_mm": trial[k]})
    write_csv(out / "backward.csv", rows)
    say(f"\n3. backward elimination (lambda {lam0:g}; remove the least useful landmark each step)"
        f"  [{(time.time() - t0) / 60:.1f} min]")
    for r in rows:
        say(f"   {r['n_landmarks']:2d} landmarks  {r['mean_surf_mm']:.3f} mm   "
            + (f"removed {r['removed']:6s} " if r["removed"] else "all             ") + f"-> {r['remaining']}")

    # 4. weighting -----------------------------------------------------------------------
    wrows, schemes = [], {}
    for c in cases:
        schemes[c.tag] = {"uniform": np.ones(K),
                          "reliability": (lambda v: v / v.mean())(1.0 / c.lmodel.lm_sd ** 2),
                          "learned": c.learned_weights(lam0, max_evals)}
        for sch, w in schemes[c.tag].items():
            for k in range(K):
                wrows.append({"model": c.tag, "scheme": sch, "landmark": names[k], "weight": float(w[k]),
                              "placement_sd_mm": float(c.lmodel.lm_sd[k])})
    write_csv(out / "weights.csv", wrows)
    rows = []
    for c, t in allt:
        rng = np.random.default_rng(1 + zlib.crc32(t["name"].encode()))
        draws = [noise_draw(rng, t["landmarks"].shape, weight_sigma) for _ in range(reps)]
        for sch, w in schemes[c.tag].items():
            rows.append({"model": c.tag, "bone": t["name"], "scheme": sch, "sigma_mm": 0, "rep": 0,
                         "surf_mean_mm": c.error(t, t["landmarks"], lam0, w)})
            for r, dn in enumerate(draws):
                rows.append({"model": c.tag, "bone": t["name"], "scheme": sch, "sigma_mm": weight_sigma, "rep": r,
                             "surf_mean_mm": c.error(t, t["landmarks"] + dn, lam0, w)})
    write_csv(out / "weighting.csv", rows)
    say(f"\n4. landmark weighting (lambda {lam0:g})  [{(time.time() - t0) / 60:.1f} min]")
    say("   mean weight per landmark over the models (placement SD = landmark scatter around its particles):")
    say("   landmark  placement SD  reliability  learned")
    w_tab = {}
    for k in range(K):
        g = lambda sch: np.mean([r["weight"] for r in wrows if r["scheme"] == sch and r["landmark"] == names[k]])
        sd = np.mean([r["placement_sd_mm"] for r in wrows if r["scheme"] == "uniform" and r["landmark"] == names[k]])
        w_tab[names[k]] = (g("reliability"), g("learned"))
        say(f"   {names[k]:8s}  {sd:9.2f} mm  {g('reliability'):11.2f}  {g('learned'):7.2f}")
    say("   scheme       sigma   mean    vs uniform [95% CI]      bones better")
    for s in (0, weight_sigma):
        uni = {(r["model"], r["bone"]): [] for r in rows}
        for r in rows:
            if r["scheme"] == "uniform" and r["sigma_mm"] == s:
                uni[(r["model"], r["bone"])].append(r["surf_mean_mm"])
        for sch in ("uniform", "reliability", "learned"):
            per = {}
            for r in rows:
                if r["scheme"] == sch and r["sigma_mm"] == s:
                    per.setdefault((r["model"], r["bone"]), []).append(r["surf_mean_mm"])
            m = np.mean([np.mean(v) for v in per.values()])
            if sch == "uniform":
                say(f"   {sch:11s} {s:5g}  {m:6.3f}")
                continue
            d = np.array([np.mean(per[k]) - np.mean(uni[k]) for k in per])
            se = d.std(ddof=1) / np.sqrt(len(d))
            say(f"   {sch:11s} {s:5g}  {m:6.3f}  {d.mean():+.3f} [{d.mean() - 1.96 * se:+.3f}, {d.mean() + 1.96 * se:+.3f}]"
                f"  {int((d < 0).sum())}/{len(d)}")
    say(f"\ndone in {(time.time() - t0) / 60:.1f} min")
    log.close()
    plots(out, sigmas, lambdas, noise_tab, drop_tab, w_tab)


def plots(out, sigmas, lambdas, noise_tab, drop_tab, w_tab) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for j, lam in enumerate(lambdas):
        ax.plot(sigmas, [noise_tab[s][j] for s in sigmas], marker="o", label=f"lambda {lam:g}")
    ax.set_xlabel("landmark placement error, 3D RMS (mm)")
    ax.set_ylabel("mean surface distance (mm)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "noise.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    order = sorted(drop_tab, key=lambda x: -x[1])
    ax.bar([n for n, _ in order], [v for _, v in order], color="#1f5fbf")
    ax.set_ylabel("error increase when left out (mm)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "drop_one.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    n = list(w_tab)
    x = np.arange(len(n))
    ax.bar(x - 0.2, [w_tab[k][0] for k in n], 0.4, label="reliability", color="#8cc8ff")
    ax.bar(x + 0.2, [w_tab[k][1] for k in n], 0.4, label="learned", color="#1f5fbf")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xticks(x, n)
    ax.set_ylabel("weight (mean 1)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "weights.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--kfold", help="label of a finished k-fold run, e.g. f10_rw8_it8000_ms0_P512")
    g.add_argument("--model", help="model spec (with --external)")
    ap.add_argument("--external", action="store_true")
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0, 1, 2, 3, 5])
    ap.add_argument("--reps", type=int, default=5, help="noise draws per bone and sigma")
    ap.add_argument("--weight-sigma", type=float, default=2.0, help="noise level for the weighting test")
    ap.add_argument("--max-evals", type=int, default=400, help="loss evaluations for the learned weights")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 model, 3 bones, few draws")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cdir = Path(cfg["_config_dir"])
    rc = recon_eval.settings(cfg.get("reconstruction", {}), cdir)
    lambdas = [float(x) for x in rc["lambdas"]]
    lam0 = float(rc["primary_lambda"])
    if args.kfold:
        cases, label = kfold_cases(cfg, args.kfold, rc), f"kfold_{args.kfold}"
    else:
        if not args.external:
            ap.error("--model needs --external (a full model has no held-out bones of its own)")
        cases, label = external_cases(cfg, args.model, rc), f"external_{args.model.replace('/', '__')}"
    sigmas, reps, max_evals = args.sigmas, args.reps, args.max_evals
    if args.quick:
        cases = cases[:1]
        cases[0].targets = cases[0].targets[:3]
        sigmas, reps, max_evals, label = [0, 2], 2, 30, label + "_quick"
    out = (cdir / cfg["output_dir"]).resolve() / f"{bone_of(cfg)}_landmarks" / label
    run_study(cases, landmark_names(cfg), out, lambdas, lam0, sigmas, reps, args.weight_sigma, max_evals)
    print(f"\nresults: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
