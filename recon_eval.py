"""
Reconstruction quality of one optimized ShapeWorks model (one trial), using the WP5 reconstruction
code (WP5_reconstruction/code: ssm_io, ssm_model, mesh_tools) without changing it.

Leave-one-out, the same procedure as `loo_validation.py --landmark-source files --pose estimate`:
for every subject i
  1. PCA from the other subjects' world particles,
  2. landmark -> particle weights (12 nearest particles) learned on the other subjects,
  3. fit the shape parameters b and the pose (rigid for a size-preserving model) to subject i's
     digitized landmarks, given in its own CT frame, for each lambda,
  4. warp the training subject closest to the mean onto the fitted particles (thin-plate spline),
  5. symmetric surface distance (mm) to subject i's groomed mesh.
Baselines per fold: mean_shape (b = 0, posed from the landmarks) and oracle (warp onto subject i's
own particles with the known pose = best possible result with this particle set and warp).

Caveat (same as in loo_validation.py): the held-out subject took part in the ShapeWorks
optimization, so its correspondences are not fully independent of the training set.

Standalone use: re-score finished trials, e.g.
    python recon_eval.py --config configs/tibia.json --csv ../runs/tibia_R_v4_stageB/trials.csv
    python recon_eval.py --config configs/femur.json --csv ../runs/femur_R_v4/trials.csv --top 10
writes recon.json + recon_errors.csv into each trial folder and recon_ranking.csv next to the csv.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sw_pipeline as pipe  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_CODE_DIR = (HERE / "../../WP5_reconstruction/code").resolve()

DEFAULTS = {
    "code_dir": str(DEFAULT_CODE_DIR),
    "lambdas": [1.0, 10.0, 100.0],
    "primary_lambda": 10.0,      # lambda used by the reconstruction app; the score uses this one
    "neighbors": 12,             # particles per interpolated landmark
    "align": "auto",             # auto: rigid for a size-preserving model, similarity if scaled
    "n_modes": None,             # None: all modes of the training set
    "baselines": True,           # mean_shape and oracle rows (one warp each per fold)
}

_WP5 = None


def wp5(code_dir) -> SimpleNamespace:
    """Import the WP5 reconstruction modules from code_dir (once)."""
    global _WP5
    if _WP5 is None:
        code_dir = Path(code_dir).resolve()
        if not (code_dir / "ssm_model.py").is_file():
            raise FileNotFoundError(f"WP5 reconstruction code not found in {code_dir} "
                                    "(set reconstruction.code_dir in the config)")
        sys.path.insert(0, str(code_dir))
        _WP5 = SimpleNamespace(io=importlib.import_module("ssm_io"),
                               model=importlib.import_module("ssm_model"),
                               mesh=importlib.import_module("mesh_tools"),
                               code_dir=code_dir)
    return _WP5


def settings(cfg_section: dict | None, config_dir: Path | None = None) -> dict:
    s = dict(DEFAULTS)
    s.update(cfg_section or {})
    code_dir = Path(s["code_dir"])
    if not code_dir.is_absolute() and config_dir is not None:
        code_dir = (Path(config_dir) / code_dir).resolve()
    s["code_dir"] = str(code_dir)
    return s


def evaluate_reconstruction(proj_file, out_dir=None, save_meshes=False, **kw) -> dict:
    """LOO reconstruction errors of the model in proj_file. Returns flat metrics (mm)."""
    s = settings(kw)
    w = wp5(s["code_dir"])
    t0 = time.time()
    subjects, _ = w.io.read_project(Path(proj_file))
    shapes = np.stack([s_.load_world_particles() for s_ in subjects])           # (S, N, 3) world
    n_lm = len(w.io.read_particles(subjects[0].landmarks_file))
    lm_ct = np.stack([w.io.read_landmark_coords(s_.landmarks_file, n_lm) for s_ in subjects])
    lm_world = np.stack([w.io.apply_transform(s_.local_to_world, l) for s_, l in zip(subjects, lm_ct)])
    align = w.io.default_align(subjects) if s["align"] == "auto" else s["align"]
    lambdas = [float(x) for x in s["lambdas"]]
    primary = float(s["primary_lambda"])
    if primary not in lambdas:
        lambdas.append(primary)

    meshes: dict = {}

    def groomed(k):  # cached; groomed meshes are in the subject's CT (local) frame
        if k not in meshes:
            meshes[k] = w.mesh.read_vtk(subjects[k].groomed)
        return meshes[k]

    rows = []
    for i, held in enumerate(subjects):
        train = [k for k in range(len(subjects)) if k != i]
        model = w.model.ShapeModel.from_particles(shapes[train], n_modes=s["n_modes"])
        sel = w.model.landmark_weights(shapes[train], lm_world[train], s["neighbors"])
        ref = train[int(np.argmin([np.linalg.norm(shapes[k] - model.mean) for k in train]))]
        ref_mesh = groomed(ref).transformed(subjects[ref].local_to_world)
        true_mesh = groomed(i)
        known = held.world_to_local

        cands = []  # (method, lambda, world particles, world -> CT transform, landmark rms)
        for lam in lambdas:
            fit = model.fit_landmarks(lm_ct[i], sel, lam, align=align)
            cands.append(("ssm_fit", lam, fit.particles, np.linalg.inv(fit.transform), fit.landmark_rms))
        if s["baselines"]:
            fit0 = model.fit_landmarks(lm_ct[i], sel, 1e12, align=align)
            cands.append(("mean_shape", np.nan, model.mean, np.linalg.inv(fit0.transform), fit0.landmark_rms))
            cands.append(("oracle", np.nan, shapes[i], known, np.nan))

        for method, lam, parts, to_ct, lm_rms in cands:
            mesh = w.mesh.warp_mesh(ref_mesh, shapes[ref], parts).transformed(to_ct)
            row = {"subject": held.name, "method": method, "lam": lam, "align": align,
                   "landmark_rms": lm_rms, "reference": subjects[ref].name}
            row.update(w.mesh.surface_distance_metrics(mesh, true_mesh))
            rows.append(row)
            if save_meshes and out_dir is not None and method == "ssm_fit" and lam == primary:
                w.mesh.write_stl(Path(out_dir) / "meshes" / f"{held.name}_LOO_reconstructed.stl", mesh)

    def mean_of(method, key, lam=None):
        v = [r[key] for r in rows if r["method"] == method and (lam is None or r["lam"] == lam)]
        return float(np.mean(v)) if v else None

    per_lam = {lam: mean_of("ssm_fit", "surf_mean", lam) for lam in lambdas}
    best_lam = min(per_lam, key=per_lam.get)
    out = {
        "recon_surf_mean_mm": per_lam[primary],
        "recon_surf_rms_mm": mean_of("ssm_fit", "surf_rms", primary),
        "recon_surf_p95_mm": mean_of("ssm_fit", "surf_p95", primary),
        "recon_hausdorff_mm": mean_of("ssm_fit", "hausdorff", primary),
        "recon_landmark_rms_mm": mean_of("ssm_fit", "landmark_rms", primary),
        "recon_worst_subject_mm": max(r["surf_mean"] for r in rows
                                      if r["method"] == "ssm_fit" and r["lam"] == primary),
        "recon_best_lambda": best_lam,
        "recon_surf_mean_best_lambda_mm": per_lam[best_lam],
    }
    for lam, v in per_lam.items():
        out[f"recon_surf_mean_lam{lam:g}_mm"] = v
    if s["baselines"]:
        out["recon_mean_shape_mm"] = mean_of("mean_shape", "surf_mean")
        out["recon_oracle_mm"] = mean_of("oracle", "surf_mean")
    out["recon_time_s"] = round(time.time() - t0, 1)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "recon_errors.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        (out_dir / "recon.json").write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- new bones
def load_training_model(proj_file, code_dir=None):
    """Training side of a reconstruction: subjects, world particles (S, N, 3) and
    world-frame landmarks (S, K, 3) of an optimized project."""
    w = wp5(code_dir or DEFAULTS["code_dir"])
    subjects, _ = w.io.read_project(Path(proj_file))
    shapes = np.stack([s_.load_world_particles() for s_ in subjects])
    n_lm = len(w.io.read_particles(subjects[0].landmarks_file))
    lm_world = np.stack([w.io.apply_transform(s_.local_to_world, w.io.read_landmark_coords(s_.landmarks_file, n_lm))
                         for s_ in subjects])
    return subjects, shapes, lm_world


def reconstruct_new(proj_file, targets, out_dir=None, save_meshes=False, **kw) -> tuple[list[dict], dict]:
    """Reconstruct bones that are NOT in the model from their landmarks and compare with their meshes.

    proj_file: optimized training project (all its subjects form the model).
    targets:   list of dicts {"name", "landmarks" (K, 3) in the bone's own frame, "mesh": path of
               the true mesh (.vtk/.stl) in that same frame}.
    Returns (per bone x method x lambda rows, summary).
    """
    s = settings(kw)
    w = wp5(s["code_dir"])
    subjects, shapes, lm_world = load_training_model(proj_file, s["code_dir"])
    align = w.io.default_align(subjects) if s["align"] == "auto" else s["align"]
    lambdas = [float(x) for x in s["lambdas"]]
    primary = float(s["primary_lambda"])
    if primary not in lambdas:
        lambdas.append(primary)

    model = w.model.ShapeModel.from_particles(shapes, n_modes=s["n_modes"])
    sel = w.model.landmark_weights(shapes, lm_world, s["neighbors"])
    ref = int(np.argmin([np.linalg.norm(x - model.mean) for x in shapes]))
    ref_mesh = w.mesh.read_vtk(subjects[ref].groomed).transformed(subjects[ref].local_to_world)

    rows = []
    for t in targets:
        lm = np.asarray(t["landmarks"], float)
        true_mesh = w.mesh.read_mesh(t["mesh"])
        cands = []
        for lam in lambdas:
            fit = model.fit_landmarks(lm, sel, lam, align=align)
            cands.append(("ssm_fit", lam, fit))
        if s["baselines"]:
            cands.append(("mean_shape", np.nan, model.fit_landmarks(lm, sel, 1e12, align=align)))
        for method, lam, fit in cands:
            to_frame = np.linalg.inv(fit.transform)
            mesh = w.mesh.warp_mesh(ref_mesh, shapes[ref], fit.particles).transformed(to_frame)
            row = {"subject": t["name"], "method": method, "lam": lam, "align": align,
                   "landmark_rms": fit.landmark_rms, "reference": subjects[ref].name,
                   "max_abs_b_sd": float(np.max(np.abs(fit.b) / np.sqrt(model.eigenvalues)))}
            row.update(w.mesh.surface_distance_metrics(mesh, true_mesh))
            rows.append(row)
            if save_meshes and out_dir is not None and method == "ssm_fit" and lam == primary:
                w.mesh.write_stl(Path(out_dir) / "meshes" / f"{t['name']}_reconstructed.stl", mesh)

    def mean_of(method, key, lam=None):
        v = [r[key] for r in rows if r["method"] == method and (lam is None or r["lam"] == lam)]
        return float(np.mean(v)) if v else None

    per_lam = {lam: mean_of("ssm_fit", "surf_mean", lam) for lam in lambdas}
    prim = [r for r in rows if r["method"] == "ssm_fit" and r["lam"] == primary]
    summ = {
        "n_bones": len(targets),
        "surf_mean_mm": per_lam[primary],
        "surf_mean_sd_mm": float(np.std([r["surf_mean"] for r in prim], ddof=1)) if len(prim) > 1 else None,
        "surf_p95_mm": mean_of("ssm_fit", "surf_p95", primary),
        "hausdorff_mm": mean_of("ssm_fit", "hausdorff", primary),
        "landmark_rms_mm": mean_of("ssm_fit", "landmark_rms", primary),
        "worst_bone_mm": max(r["surf_mean"] for r in prim),
        "worst_bone": max(prim, key=lambda r: r["surf_mean"])["subject"],
        "best_lambda": min(per_lam, key=per_lam.get),
    }
    for lam, v in per_lam.items():
        summ[f"surf_mean_lam{lam:g}_mm"] = v
    if s["baselines"]:
        summ["mean_shape_mm"] = mean_of("mean_shape", "surf_mean")

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "errors.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    return rows, summ


# --------------------------------------------------------------------------- standalone
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True, help="trials.csv of a finished study")
    ap.add_argument("--config", type=Path, default=None, help="for the 'reconstruction' settings")
    ap.add_argument("--top", type=int, default=None, help="only the N best trials by the stored score")
    ap.add_argument("--trials", nargs="*", default=None, help="only these trial ids")
    ap.add_argument("--force", action="store_true", help="recompute trials that already have recon.json")
    args = ap.parse_args(argv)

    sec, cdir = {}, None
    if args.config:
        sec = json.loads(args.config.read_text(encoding="utf-8")).get("reconstruction", {})
        cdir = args.config.resolve().parent
    s = settings(sec, cdir)

    with open(args.csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    rows.sort(key=lambda r: float(r["score"]))
    if args.trials:
        rows = [r for r in rows if r["trial"] in args.trials]
    if args.top:
        rows = rows[:args.top]

    out_rows = []
    for r in rows:
        tdir = Path(r["trial_dir"])
        cached = tdir / "recon.json"
        if cached.exists() and not args.force:
            m = json.loads(cached.read_text())
        else:
            print(f"trial {r['trial']}: reconstructing ...", flush=True)
            m = evaluate_reconstruction(pipe.project_file(tdir), tdir, **s)
        print(f"trial {r['trial']:>12}: recon {m['recon_surf_mean_mm']:.3f} mm "
              f"(best lambda {m['recon_best_lambda']:g}: {m['recon_surf_mean_best_lambda_mm']:.3f}; "
              f"oracle {m.get('recon_oracle_mm', float('nan')):.3f}; "
              f"mean shape {m.get('recon_mean_shape_mm', float('nan')):.3f})  old score {float(r['score']):.3f}",
              flush=True)
        keep = {k: r.get(k) for k in ("trial", "score", "optimize.number_of_particles",
                                       "optimize.starting_regularization", "optimize.ending_regularization",
                                       "optimize.relative_weighting", "optimize.use_landmarks",
                                       "optimize.multiscale", "generalization_K_mm", "landmark_transfer_mm",
                                       "trial_dir")}
        out_rows.append({**keep, **m})

    out_rows.sort(key=lambda r: r["recon_surf_mean_mm"])
    out = args.csv.parent / "recon_ranking.csv"
    with open(out, "w", newline="") as f:
        cols = list(dict.fromkeys(k for r in out_rows for k in r))
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(out_rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
