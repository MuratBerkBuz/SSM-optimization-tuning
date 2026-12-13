"""
Copy reconstructed bones (and the matching true bones) out of runs/ into one easy-to-browse folder:

  ../reconstructed_bones/
    <bone>/<test>/<model>/<bone id>_reconstructed.stl     reconstruction from the landmarks (lambda 10)
    <bone>/<test>/true/<bone id>_true.stl                  groomed true bone, same coordinate frame
    <bone>/<test>/<model>/errors_per_bone.csv              surface distances per bone (mm)
    <bone>/<test>/comparison.csv                           models side by side + paired difference

  tests: VSD_unseen (external tibias), P8_P9_unseen (two new femurs), kfold_unseen (held-out folds), LOO_training (leave-one-out
  with the full model: the bone took part in the ShapeWorks optimization -> optimistic).
Reconstruction and true bone are in the same frame (the bone's own CT frame): load both in a viewer
(e.g. ParaView, MeshLab, 3D Slicer) to overlay them.

  python export_reconstructions.py
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recon_eval  # noqa: E402
import sw_pipeline as pipe  # noqa: E402

RUNS = HERE / "runs"
OUT = HERE.parent / "reconstructed_bones"

# (bone, test, model label, folder with errors.csv/recon_errors.csv + meshes, true-mesh lookup)
MODELS = {
    "femur": {"R052_settings": "femur_R_manual/trials/f08_runlog_R052",
              "pipeline_v4_best_A0071": "femur_R_v4_stageB/trials/A0071_P512"},
    "tibia": {"R054_settings": "tibia_R_manual/trials/t08_runlog_R054",
              "pipeline_v5_best_A0045": "tibia_R_v5_recon_stageB/trials/A0045_P512"},
}
KFOLD = {"femur": {"R052_settings": "f08_runlog_R052_P512",
                   "pipeline_v4_best_A0071": "femur_R_v4_stageB__A0071_P512_P512"}}
# bone -> (test folder name, description, {label: runs/<bone>_external/<model>})
EXTERNAL = {"tibia": ("VSD_unseen", "external dataset",
                      {"R054_settings": "t08_runlog_R054",
                       "pipeline_v5_best_A0045": "tibia_R_v5_recon_stageB__A0045_P512"}),
            "femur": ("P8_P9_unseen", "two new femurs, landmarks placed by hand",
                      {"R052_settings": "f08_runlog_R052",
                       "pipeline_v4_best_A0071": "femur_R_v4_stageB__A0071_P512"})}


def to_stl(src: Path, dst: Path) -> None:
    w = recon_eval.wp5(recon_eval.DEFAULTS["code_dir"])
    if not dst.exists():
        w.mesh.write_stl(dst, w.mesh.read_mesh(src))


def per_bone(rows, lam=10.0):
    out = {}
    for r in rows:
        if r["method"] == "ssm_fit" and float(r["lam"]) == lam:
            out[r["subject"]] = {k: float(r[k]) for k in ("surf_mean", "surf_p95", "hausdorff", "landmark_rms")}
    return out


def write_model(dst: Path, meshes: list[Path], errs: dict) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for m in meshes:
        name = m.name.replace("_LOO_reconstructed", "_reconstructed")
        shutil.copy2(m, dst / name)
    with open(dst / "errors_per_bone.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["bone", "surf_mean_mm", "surf_p95_mm", "hausdorff_mm", "landmark_rms_mm"])
        for b, e in sorted(errs.items()):
            wr.writerow([b, *(round(e[k], 4) for k in ("surf_mean", "surf_p95", "hausdorff", "landmark_rms"))])


def comparison(test_dir: Path, per_model: dict) -> list[str]:
    names = list(per_model)
    bones = sorted(set.intersection(*(set(v) for v in per_model.values())))
    with open(test_dir / "comparison.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["bone"] + [f"{n}_surf_mean_mm" for n in names])
        for b in bones:
            wr.writerow([b] + [round(per_model[n][b]["surf_mean"], 4) for n in names])
    lines = []
    for n in names:
        v = np.array([per_model[n][b]["surf_mean"] for b in bones])
        lines.append(f"    {n:28s} mean {v.mean():.3f} mm  SD {v.std(ddof=1):.3f}  worst {v.max():.2f}  (n={len(v)})")
    if len(names) == 2:
        d = np.array([per_model[names[0]][b]["surf_mean"] - per_model[names[1]][b]["surf_mean"] for b in bones])
        se = d.std(ddof=1) / np.sqrt(len(d))
        lines.append(f"    paired {names[0]} - {names[1]}: {d.mean():+.3f} mm, 95% CI [{d.mean() - 1.96 * se:+.3f}, "
                     f"{d.mean() + 1.96 * se:+.3f}], {names[0]} better on {int((d < 0).sum())}/{len(d)} bones")
    return lines


def main():
    OUT.mkdir(exist_ok=True)
    report = []
    for bone, models in MODELS.items():
        # LOO with the full models
        tdir = OUT / bone / "LOO_training"
        per_model, true_src = {}, {}
        for label, rel in models.items():
            mdir = RUNS / rel / "recon_loo_meshes"
            if not (mdir / "recon_errors.csv").exists():
                continue
            rows = list(csv.DictReader(open(mdir / "recon_errors.csv", newline="")))
            per_model[label] = per_bone(rows)
            write_model(tdir / label, sorted((mdir / "meshes").glob("*.stl")), per_model[label])
            w = recon_eval.wp5(recon_eval.DEFAULTS["code_dir"])
            for s in w.io.read_project(pipe.project_file(RUNS / rel))[0]:
                true_src[s.name] = s.groomed
        if per_model:
            (tdir / "true").mkdir(parents=True, exist_ok=True)
            for n, src in true_src.items():
                to_stl(src, tdir / "true" / f"{n}_true.stl")
            report += [f"{bone} LOO_training (bone was in the optimization - optimistic):"] + comparison(tdir, per_model)

        # k-fold held-out
        if bone in KFOLD:
            tdir = OUT / bone / "kfold_unseen"
            per_model = {}
            for label, kl in KFOLD[bone].items():
                kdir = RUNS / f"{bone}_kfold" / kl
                if not (kdir / "summary.json").exists():
                    continue
                rows = list(csv.DictReader(open(kdir / "heldout_errors.csv", newline="")))
                per_model[label] = per_bone(rows)
                write_model(tdir / label, sorted(kdir.glob("fold*/recon/meshes/*.stl")), per_model[label])
            if per_model:
                gdir = next((RUNS / f"{bone}_kfold" / "groom_cache").glob("groom_*/groomed"))
                (tdir / "true").mkdir(parents=True, exist_ok=True)
                for src in gdir.glob("*.vtk"):
                    to_stl(src, tdir / "true" / src.name.replace("_groomed.vtk", "_true.stl"))
                report += [f"{bone} kfold_unseen (5 folds, ShapeWorks re-optimized without the fold):"] + \
                          comparison(tdir, per_model)

        # external bones
        if bone in EXTERNAL:
            test, desc, ext_models = EXTERNAL[bone]
            tdir = OUT / bone / test
            per_model = {}
            for label, el in ext_models.items():
                edir = RUNS / f"{bone}_external" / el
                if not (edir / "summary.json").exists():
                    continue
                rows = list(csv.DictReader(open(edir / "errors.csv", newline="")))
                per_model[label] = per_bone(rows)
                write_model(tdir / label, sorted((edir / "meshes").glob("*.stl")), per_model[label])
            if per_model:
                gdir = next((RUNS / f"{bone}_external" / "groom_cache").glob("groom_*/groomed"))
                (tdir / "true").mkdir(parents=True, exist_ok=True)
                for src in gdir.glob("*.vtk"):
                    to_stl(src, tdir / "true" / src.name.replace("_groomed.vtk", "_true.stl"))
                report += [f"{bone} {test} ({desc}):"] + comparison(tdir, per_model)

    text = "\n".join(report)
    (OUT / "summary.txt").write_text(text + "\n\n" + (__doc__ or ""), encoding="utf-8")
    print(text)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
