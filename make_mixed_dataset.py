"""
Build the mixed tibia data set (Keast + VSD) in ONE common frame, for training ShapeWorks on both.

The Keast tibias in data_aligned_tibia_R were rigidly pre-aligned by their landmarks
(prealign_stls.py, Kabsch to a mean reference). The VSD tibias are in their own CT frames, so each
VSD bone is aligned the same way: rotation + translation (no scaling, no reflection) of its
landmarks onto data_aligned_tibia_R/reference_landmarks.particles, applied to its mesh too.
The Keast files are copied unchanged.

  python make_mixed_dataset.py              (defaults below; does nothing if the folder is complete)

Output folder (default ../data_aligned_tibia_mix_R): <name>.stl + <name>_landmarks.particles for
all bones, landmark_names.txt, reference_landmarks.particles, mix_log.csv (source, rigid landmark
residual of each VSD bone).
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recon_eval  # noqa: E402

KEAST = HERE / "../data_aligned_tibia_R"
VSD = HERE / "../Tibia_R_vsd_for_testing"
OUT = HERE / "../data_aligned_tibia_mix_R"
SUFFIX = "_landmarks.particles"


def pairs(folder: Path) -> list[tuple[str, Path, Path]]:
    return [(s.stem, s, folder / f"{s.stem}{SUFFIX}") for s in sorted(folder.glob("*.stl"))
            if (folder / f"{s.stem}{SUFFIX}").exists()]


def write_lm(path: Path, lm: np.ndarray) -> None:
    path.write_text("".join("    ".join(f"{v:.6f}" for v in p) + "\n" for p in lm))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keast", type=Path, default=KEAST)
    ap.add_argument("--vsd", type=Path, default=VSD)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    keast, vsd, out = args.keast.resolve(), args.vsd.resolve(), args.out.resolve()
    w = recon_eval.wp5(recon_eval.DEFAULTS["code_dir"])

    kp, vp = pairs(keast), pairs(vsd)
    clash = {n for n, _, _ in kp} & {n for n, _, _ in vp}
    if clash:
        raise SystemExit(f"names used in both data sets: {sorted(clash)}")
    if (out / "mix_log.csv").exists() and len(pairs(out)) == len(kp) + len(vp):
        print(f"{out}: complete ({len(kp)} Keast + {len(vp)} VSD), nothing to do")
        return 0

    ref = np.loadtxt(keast / "reference_landmarks.particles", ndmin=2)[:, :3]
    out.mkdir(parents=True, exist_ok=True)
    for f in ("landmark_names.txt", "reference_landmarks.particles"):
        shutil.copy2(keast / f, out / f)
    log = []
    for n, stl, lm in kp:
        shutil.copy2(stl, out / stl.name)
        shutil.copy2(lm, out / lm.name)
        log.append({"name": n, "source": "Keast", "rigid_residual_rms_mm": "", "det_R": ""})
    for n, stl, lmf in vp:
        lm = np.loadtxt(lmf, ndmin=2)[:, :3]
        if lm.shape != ref.shape:
            raise SystemExit(f"{lmf.name}: {lm.shape[0]} landmarks, reference has {ref.shape[0]}")
        T = w.model.kabsch(lm, ref, scale=False)
        lm_a = lm @ T[:3, :3].T + T[:3, 3]
        mesh = w.mesh.read_stl(stl)
        w.mesh.write_stl(out / stl.name, w.mesh.Mesh(mesh.points @ T[:3, :3].T + T[:3, 3], mesh.faces))
        write_lm(out / lmf.name, lm_a)
        log.append({"name": n, "source": "VSD",
                    "rigid_residual_rms_mm": round(float(np.sqrt(((lm_a - ref) ** 2).sum(1).mean())), 3),
                    "det_R": round(float(np.linalg.det(T[:3, :3])), 6)})
    with open(out / "mix_log.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(log[0]))
        wr.writeheader()
        wr.writerows(log)
    res = [float(r["rigid_residual_rms_mm"]) for r in log if r["source"] == "VSD"]
    print(f"{out}: {len(kp)} Keast copied, {len(vp)} VSD aligned (landmark residual to the reference: "
          f"median {np.median(res):.1f} mm, max {max(res):.1f} mm)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
