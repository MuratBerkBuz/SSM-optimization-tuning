"""
External test: reconstruct bones from another dataset (never seen by the model) from their
landmarks and compare with their own meshes.

For tibia: the 26 VSD right tibias in Tibia_R_vsd_for_testing (<name>.stl + <name>_landmarks.particles,
same 8 landmarks in the same order, in each bone's own CT frame). Training tibias come from another
source (Keast et al.), so the error also contains the difference between the two datasets
(segmentation, scanner, population) - a test of generalization to a new source.

Steps
  1. groom the test STLs once with the SAME groom settings as the training bones (fill holes,
     smoothing, remesh; no alignment), so prediction and truth are processed alike,
  2. quality check of the test landmarks: distance of each landmark to its bone surface and
     inter-landmark distances compared with the training set (flags typos / wrong order),
  3. per model: PCA + landmark weights from ALL training bones, rigid pose + shape fit to each test
     bone's landmarks, thin-plate-spline warp, symmetric surface distance to the groomed test mesh.

Use it only to compare a few finished candidate models, not for tuning.

  python external_test.py --config configs/tibia.json --models t03_rw_5 t05_multiscale
  python external_test.py --config configs/tibia.json --models tibia_R_v4_stageB/A0051_P512

Output: runs/<bone>_external/<model>/ (errors.csv, summary.json, meshes/*.stl),
runs/<bone>_external/landmark_qc.csv, runs/<bone>_external/external_summary.csv (one row per model).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import recon_eval  # noqa: E402
import sw_pipeline as pipe  # noqa: E402
from run_param_search import load_config  # noqa: E402
from run_variant import resolve_trial  # noqa: E402


def bone_of(cfg) -> str:
    return cfg["study_name"].split("_")[0]


def groom_test_set(cfg: dict, test_dir: Path, out_root: Path) -> list[dict]:
    """Groom the test bones (cached). Returns targets: name, landmarks (CT frame), groomed mesh."""
    groom_p = {k: v["fixed"] for k, v in cfg["search_space"]["groom"].items() if "fixed" in v}
    proj = pipe.build_project_from_folder(test_dir)
    exe = pipe.find_shapeworks_exe(cfg.get("shapeworks_exe"))
    gfile = pipe.run_groom(proj, groom_p, out_root / "groom_cache", exe,
                           cfg.get("timeouts_s", {}).get("groom", 3600))
    gproj = json.loads(gfile.read_text(encoding="utf-8"))
    targets = []
    for row in gproj["data"]:
        mesh = (gfile.parent / row["groomed_1"].replace("\\", "/")).resolve()
        lm = (gfile.parent / row["landmarks_file_1"].replace("\\", "/")).resolve()
        targets.append({"name": row["name"], "landmarks": np.loadtxt(lm, ndmin=2)[:, :3], "mesh": mesh})
    return targets


def landmark_qc(targets: list[dict], train_lm: np.ndarray, names: list[str], out_csv: Path) -> list[str]:
    """Landmark-to-surface distance and pairwise-distance z-scores against the training set."""
    w = recon_eval.wp5(recon_eval.DEFAULTS["code_dir"])
    iu = np.triu_indices(train_lm.shape[1], 1)
    d_train = np.linalg.norm(train_lm[:, :, None] - train_lm[:, None, :], axis=-1)[:, iu[0], iu[1]]
    mu, sd = d_train.mean(0), d_train.std(0, ddof=1)
    rows, warnings = [], []
    for t in targets:
        lm = t["landmarks"]
        surf = w.mesh.SurfaceDistance(w.mesh.read_mesh(t["mesh"]))(lm)
        d = np.linalg.norm(lm[:, None] - lm[None, :], axis=-1)[iu]
        z = (d - mu) / sd
        k = int(np.argmax(np.abs(z)))
        row = {"bone": t["name"], "max_landmark_to_surface_mm": float(surf.max()),
               "worst_landmark_to_surface": names[int(np.argmax(surf))] if names else int(np.argmax(surf)),
               "max_abs_z_pair_distance": float(abs(z[k])),
               "worst_pair": f"{names[iu[0][k]]}-{names[iu[1][k]]}" if names else f"{iu[0][k]}-{iu[1][k]}"}
        row.update({f"surf_{names[i] if names else i}_mm": float(surf[i]) for i in range(len(surf))})
        rows.append(row)
        if abs(z[k]) > 4:
            warnings.append(f"{t['name']}: distance {row['worst_pair']} is {z[k]:+.1f} SD from the training "
                            "bones (wrong order or a typo?)")
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return warnings


def append_summary(path: Path, row: dict) -> None:
    with pipe.file_lock(path.with_suffix(".lock")):
        rows = list(csv.DictReader(open(path, newline=""))) if path.exists() else []
        rows = [r for r in rows if r.get("model") != row["model"]] + [row]
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            wr.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--models", nargs="+", required=True,
                    help="variant names of the manual study, <study>/<trial>, or trial folders")
    ap.add_argument("--test-dir", type=Path, default=None, help="default: external_test.dir in the config")
    ap.add_argument("--force", action="store_true", help="recompute models that already have a summary")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cdir = Path(cfg["_config_dir"])
    test_dir = args.test_dir or (cdir / cfg.get("external_test", {}).get("dir", "")).resolve()
    if not test_dir.is_dir():
        raise SystemExit(f"test folder not found: {test_dir} (set external_test.dir in the config)")
    rc = recon_eval.settings(cfg.get("reconstruction", {}), cdir)
    recon_eval.wp5(rc["code_dir"])
    out_root = (cdir / cfg["output_dir"]).resolve() / f"{bone_of(cfg)}_external"
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"test bones: {test_dir}")
    targets = groom_test_set(cfg, test_dir, out_root)
    print(f"{len(targets)} test bones groomed")

    for spec in args.models:
        tdir = resolve_trial(cfg, spec)
        label = spec.replace("/", "__")
        mdir = out_root / label
        if (mdir / "summary.json").exists() and not args.force:
            print(f"{label}: already done, skipped")
            continue
        _, _, lm_world = recon_eval.load_training_model(pipe.project_file(tdir), rc["code_dir"])
        names = [l.split(":")[0].strip() for l in
                 (Path(cfg["_config_dir"]) / cfg["source_dir"] / "landmark_names.txt").read_text().splitlines()
                 if l.strip()]
        for wmsg in landmark_qc(targets, lm_world, names, out_root / "landmark_qc.csv"):
            print("  LANDMARK WARNING:", wmsg)
        print(f"{label}: reconstructing {len(targets)} bones ...", flush=True)
        _, summ = recon_eval.reconstruct_new(pipe.project_file(tdir), targets, mdir, save_meshes=True, **rc)
        (mdir / "model.txt").write_text(str(pipe.project_file(tdir)))
        print(f"{label}: mean surface distance {summ['surf_mean_mm']:.3f} mm (SD {summ['surf_mean_sd_mm']:.3f}), "
              f"p95 {summ['surf_p95_mm']:.2f}, worst {summ['worst_bone']} {summ['worst_bone_mm']:.2f} mm, "
              f"mean shape {summ.get('mean_shape_mm', float('nan')):.3f} mm")
        append_summary(out_root / "external_summary.csv", {"model": label, "trial_dir": str(tdir), **summ})
    print(f"\nsummary: {out_root / 'external_summary.csv'}")


if __name__ == "__main__":
    main()
