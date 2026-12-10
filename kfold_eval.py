"""
K-fold held-out test of candidate parameter sets: the honest internal comparison.

The LOO reconstruction (recon_eval.py) re-uses one ShapeWorks model that was optimized WITH the
held-out bone, so its correspondence is not independent. Here, for every fold, ShapeWorks optimize
is run again on the other folds only (~80 % of the bones); the held-out bones are then
reconstructed from their landmarks only and compared with their groomed meshes. Every bone is
held out exactly once, and the folds are the same for every candidate (fixed seed), so candidates
can be compared bone by bone (paired).

Cost: k optimizations per candidate (k = 5 -> 5x a normal run). Suited to the Linux PC.

  python kfold_eval.py --config configs/femur.json --candidates f03_rw_5 f05_multiscale --particles 512
  python kfold_eval.py --config configs/tibia.json --candidates defaults t03_rw_5 --k 5
  python kfold_eval.py --config configs/tibia.json --compare          # paired table of finished candidates

Candidates: 'defaults' (manual.defaults in the config), a variant of the manual study, or
<study>/<trial>. --particles / --set override their parameters. Regularization fractions use the
largest eigenvalue of the full cohort at that particle count (one pilot run per particle count).
Unfinished folds are resumed when the same command is run again.

Output: runs/<bone>_kfold/<label>/fold<i>/ (<label>_fold<i>.swproj of the fold model, recon/),
<label>/heldout_errors.csv, <label>/summary.json, runs/<bone>_kfold/kfold_summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import recon_eval  # noqa: E402
import sw_pipeline as pipe  # noqa: E402
from external_test import append_summary, bone_of  # noqa: E402
from run_param_search import Runner, keep_awake, load_config  # noqa: E402
from run_variant import apply_sets, manual_cfg, resolve_trial  # noqa: E402


def candidate_params(cfg: dict, spec: str) -> dict:
    if spec == "defaults":
        return dict(cfg["manual"]["defaults"])
    r = json.loads((resolve_trial(cfg, spec) / "result.json").read_text())
    opt = {k[9:]: v for k, v in r.items() if k.startswith("optimize.")}
    if "starting_regularization_frac" in opt:
        opt.pop("starting_regularization", None)
        opt.pop("ending_regularization", None)
    return opt


def make_folds(names: list[str], k: int, seed: int) -> list[list[str]]:
    order = np.random.default_rng(seed).permutation(sorted(names))
    return [sorted(map(str, f)) for f in np.array_split(order, k)]


def subset_project(groom_file: Path, keep: list[str], tag: str) -> Path:
    """Groomed project with only the training subjects of a fold (same folder -> paths stay valid)."""
    out = groom_file.parent / f"subset_{tag}.swproj"
    with pipe.file_lock(out.with_suffix(".lock")):
        if not out.exists():
            proj = json.loads(groom_file.read_text(encoding="utf-8"))
            proj["data"] = [r for r in proj["data"] if r["name"] in set(keep)]
            out.write_text(json.dumps(proj, indent=4), encoding="utf-8")
    return out


def run_candidate(runner: Runner, cfg: dict, spec: str, label: str, opt_p: dict, k: int, seed: int,
                  out_root: Path, rc: dict) -> dict:
    groom_p = {kk: v["fixed"] for kk, v in cfg["search_space"]["groom"].items() if "fixed" in v}
    gfile = runner.groom(groom_p)
    gproj = json.loads(gfile.read_text(encoding="utf-8"))
    subj = {r["name"]: r for r in gproj["data"]}
    folds = make_folds(list(subj), k, seed)
    sw_opt, derived = runner.to_shapeworks(opt_p, groom_p)
    cdir = out_root / label
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "candidate.json").write_text(json.dumps(
        {"candidate": spec, "optimize": opt_p, "shapeworks_optimize": sw_opt, **derived,
         "k": k, "seed": seed, "folds": folds}, indent=2))

    all_rows, fold_means, opt_times = [], [], []
    for i, held in enumerate(folds):
        fdir = cdir / f"fold{i}"
        done = fdir / "recon" / "summary.json"
        if not done.exists():
            train = [n for n in subj if n not in held]
            sub = subset_project(gfile, train, f"k{k}_s{seed}_f{i}")
            print(f"  [{label}] fold {i + 1}/{k}: optimize on {len(train)} bones, hold out {held}", flush=True)
            proj_file, t_opt = pipe.run_optimize(sub, sw_opt, fdir, runner.exe, runner.timeouts["optimize"],
                                               name=f"{label}_fold{i}")
            (fdir / "optimize_time_s.txt").write_text(f"{t_opt:.1f}")
            targets = []
            for n in held:
                r = subj[n]
                targets.append({"name": n,
                                "landmarks": np.loadtxt(gfile.parent / r["landmarks_file_1"].replace("\\", "/"),
                                                        ndmin=2)[:, :3],
                                "mesh": (gfile.parent / r["groomed_1"].replace("\\", "/")).resolve()})
            recon_eval.reconstruct_new(proj_file, targets, fdir / "recon", save_meshes=True, **rc)
        rows = list(csv.DictReader(open(fdir / "recon" / "errors.csv", newline="")))
        for r in rows:
            r["fold"] = i
        all_rows += rows
        fold_means.append(json.loads(done.read_text())["surf_mean_mm"])
        tf = fdir / "optimize_time_s.txt"
        opt_times.append(float(tf.read_text()) if tf.exists() else float("nan"))
        print(f"  [{label}] fold {i + 1}/{k}: held-out mean surface distance {fold_means[-1]:.3f} mm", flush=True)

    with open(cdir / "heldout_errors.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        wr.writeheader()
        wr.writerows(all_rows)
    lam = float(rc["primary_lambda"])
    prim = [r for r in all_rows if r["method"] == "ssm_fit" and float(r["lam"]) == lam]
    surf = np.array([float(r["surf_mean"]) for r in prim])
    lams = sorted({float(r["lam"]) for r in all_rows if r["method"] == "ssm_fit"})
    summ = {"candidate": spec, "label": label, "n_bones": len(prim), "k": k, "seed": seed,
            "particles": opt_p.get("number_of_particles"),
            "heldout_surf_mean_mm": float(surf.mean()), "heldout_surf_sd_mm": float(surf.std(ddof=1)),
            "heldout_surf_p95_mm": float(np.mean([float(r["surf_p95"]) for r in prim])),
            "heldout_hausdorff_mm": float(np.mean([float(r["hausdorff"]) for r in prim])),
            "heldout_worst_bone_mm": float(surf.max()),
            "heldout_worst_bone": prim[int(surf.argmax())]["subject"],
            "heldout_mean_shape_mm": float(np.mean([float(r["surf_mean"]) for r in all_rows
                                                    if r["method"] == "mean_shape"])),
            "fold_means_mm": json.dumps([round(x, 4) for x in fold_means]),
            "optimize_time_s_mean": float(np.nanmean(opt_times))}
    for l_ in lams:
        summ[f"heldout_surf_mean_lam{l_:g}_mm"] = float(np.mean(
            [float(r["surf_mean"]) for r in all_rows if r["method"] == "ssm_fit" and float(r["lam"]) == l_]))
    summ.update({f"optimize.{kk}": v for kk, v in opt_p.items()})
    (cdir / "summary.json").write_text(json.dumps(summ, indent=2))
    append_summary(out_root / "kfold_summary.csv", {"model": label, **summ})
    return summ


def compare(out_root: Path, lam: float) -> None:
    """Paired comparison of all finished candidates (same folds -> same held-out bones)."""
    per = {}
    for f in sorted(out_root.glob("*/heldout_errors.csv")):
        rows = [r for r in csv.DictReader(open(f, newline=""))
                if r["method"] == "ssm_fit" and float(r["lam"]) == lam]
        per[f.parent.name] = {r["subject"]: float(r["surf_mean"]) for r in rows}
    if not per:
        print("no finished candidates")
        return
    names = sorted(per, key=lambda n: np.mean(list(per[n].values())))
    best = names[0]
    print(f"held-out mean surface distance (lambda {lam:g}), paired against the best ({best}):")
    print(f"{'candidate':40s} {'mean':>7s} {'diff':>7s} {'95% CI of diff':>18s} {'bones better':>13s}")
    for n in names:
        common = sorted(set(per[n]) & set(per[best]))
        d = np.array([per[n][s] - per[best][s] for s in common])
        m = np.mean(list(per[n].values()))
        if n == best or len(d) < 2:
            print(f"{n:40s} {m:7.3f}")
            continue
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"{n:40s} {m:7.3f} {d.mean():+7.3f}   [{d.mean() - 1.96 * se:+.3f}, {d.mean() + 1.96 * se:+.3f}]"
              f" {int((d < 0).sum()):>6d}/{len(d)}")
    print("A CI that contains 0 means the two candidates are not distinguishable on these bones.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--candidates", nargs="*", default=[])
    ap.add_argument("--particles", type=int, default=None, help="override number_of_particles")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override parameters")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="fold split (keep fixed to compare candidates)")
    ap.add_argument("--label-suffix", default="", help="added to the output folder name")
    ap.add_argument("--compare", action="store_true", help="print the paired comparison and exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cdir = Path(cfg["_config_dir"])
    out_root = (cdir / cfg["output_dir"]).resolve() / f"{bone_of(cfg)}_kfold"
    rc = recon_eval.settings(cfg.get("reconstruction", {}), cdir)
    if args.compare:
        compare(out_root, float(rc["primary_lambda"]))
        return 0
    if not args.candidates:
        ap.error("--candidates is required")

    keep_awake()
    kcfg = dict(manual_cfg(cfg))
    kcfg["study_name"] = f"{bone_of(cfg)}_kfold"   # groom cache + pilot eigenvalues live here
    kcfg["reconstruction"] = dict(cfg.get("reconstruction", {}), enabled=False)
    runner = Runner(kcfg, smoke=False, stage="A")
    for spec in args.candidates:
        opt_p = candidate_params(cfg, spec)
        sets = list(args.set) + ([f"number_of_particles={args.particles}"] if args.particles else [])
        opt_p = apply_sets(opt_p, sets)
        label = spec.replace("/", "__") + f"_P{opt_p['number_of_particles']}" + args.label_suffix
        if (out_root / label / "summary.json").exists():
            print(f"{label}: already done, skipped")
            continue
        t0 = time.time()
        print(f"\n=== {label}: {args.k}-fold held-out test ===", flush=True)
        s = run_candidate(runner, cfg, spec, label, opt_p, args.k, args.seed, out_root, rc)
        print(f"=== {label}: held-out {s['heldout_surf_mean_mm']:.3f} mm (SD {s['heldout_surf_sd_mm']:.3f}), "
              f"mean shape {s['heldout_mean_shape_mm']:.3f} mm, {(time.time() - t0) / 3600:.2f} h ===", flush=True)
    compare(out_root, float(rc["primary_lambda"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
