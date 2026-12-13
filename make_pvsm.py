"""
ParaView state (.pvsm) of reconstructed vs true bones from reconstructed_bones/<bone>/<test>/.
Run with ParaView's pvpython:
  pvpython make_pvsm.py <test folder> <all|best|worst|seed> [screenshot.png] [--same-frame] [--flip]
Pipeline model (name starts with "pipeline") blue, the other model light blue, true bone yellow,
opacity 0.75. best/worst = 5 bones with the lowest/highest error (mean of both models).
Each bone is turned so its long axis is vertical (--same-frame: one rotation for all bones, for
data sets that are already aligned to each other; otherwise each bone is spun about its long axis
to face the same way as the first bone; --flip turns everything upside down) and the
bones are placed side by side, 7 per row. A bone's meshes keep their relative position.
"""
import csv, random, sys
from pathlib import Path
import numpy as np
from paraview.simple import *
from paraview import servermanager as sm
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.util.numpy_support import vtk_to_numpy

flags = {a for a in sys.argv[1:] if a.startswith("--")}
args = [a for a in sys.argv[1:] if not a.startswith("--")]
base = Path(args[0]).resolve()
rows = {r["bone"]: r for r in csv.DictReader(open(base / "comparison.csv"))}
mcols = [c for c in next(iter(rows.values())) if c.endswith("_surf_mean_mm")]
mnames = [c[:-len("_surf_mean_mm")] for c in mcols]
mnames.sort(key=lambda m: not m.startswith("pipeline"))       # pipeline model first (blue)
mode = args[1]                       # all | best | worst | random seed (number)
err_both = lambda b: sum(float(rows[b][c]) for c in mcols) / len(mcols)
if mode == "all":
    bones = sorted(rows)
elif mode in ("best", "worst"):
    bones = sorted(rows, key=err_both, reverse=(mode == "worst"))[:5]
else:
    random.seed(int(mode)); bones = sorted(random.sample(sorted(rows), 5))
per_row = 7 if len(bones) > 7 else len(bones)
print("bones:", bones)
short = lambda m: m.split("_")[-1] if m.startswith("pipeline") else m.split("_")[0]
cols = [[0.0, 0.25, 1.0], [0.55, 0.8, 1.0]]
models = [(short(m), base / m, "_reconstructed.stl", cols[k], f"{m}_surf_mean_mm") for k, m in enumerate(mnames)]
models.append(("true", base / "true", "_true.stl", [1.0, 0.9, 0.0], None))

def pts(path):
    r = STLReader(FileNames=[str(path)]); r.UpdatePipeline()
    p = vtk_to_numpy(sm.Fetch(r).GetPoints().GetData()).astype(float); Delete(r); return p

def frame(p):
    """Rotation putting the long axis on +z (wide proximal end up) and the 2nd axis on x."""
    c = p.mean(0); u, s, vt = np.linalg.svd(p - c, full_matrices=False)
    a1, a2 = vt[0], vt[1]
    t = (p - c) @ a1
    top, bot = p[t > np.percentile(t, 85)], p[t < np.percentile(t, 15)]
    if np.ptp(top @ a2) < np.ptp(bot @ a2):      # plateau (wider end) goes up
        a1 = -a1
    if "--flip" in flags:
        a1, a2 = -a1, -a2
    a3 = np.cross(a1, a2)
    R = np.vstack([a2, a3, a1])                    # rows: new x, y, z  (det +1, no mirroring)
    return R, c

view = GetActiveViewOrCreate("RenderView")
view.OrientationAxesVisibility = 1
step = hstep = None
for i, bone in enumerate(bones):
    p = pts(base / "true" / f"{bone}_true.stl")
    if i == 0 or "--same-frame" not in flags:
        R, c0 = frame(p)
    c = p.mean(0)
    if i == 0:
        first = ((p - c) @ R.T)[::max(1, len(p) // 1500)]
    elif "--same-frame" not in flags:     # spin 180 deg about the long axis if that matches bone 0 better
        R2 = np.diag([-1.0, -1.0, 1.0]) @ R
        sub = (p - c)[::max(1, len(p) // 1500)]
        cost = lambda RR: np.sqrt((((sub @ RR.T)[:, None] - first[None]) ** 2).sum(-1)).min(1).mean()
        if cost(R2) < cost(R):
            R = R2
    if step is None:
        ext = np.ptp((p - c) @ R.T, axis=0)
        step, hstep = 1.3 * ext[:2].max(), 1.15 * ext[2]
    m = vtkMatrix4x4()
    for r in range(3):
        for k in range(3):
            m.SetElement(r, k, R[r, k])
    vt = vtkTransform(); vt.SetMatrix(m)
    ang = vt.GetOrientation()
    trans = np.array([(i % per_row) * step, 0, -(i // per_row) * hstep]) - R @ c
    for tag, d, suf, col, key in models:
        rd = STLReader(registrationName=f"{bone}_{tag}_file", FileNames=[str(d / f"{bone}{suf}")])
        err = f" ({float(rows[bone][key]):.2f} mm)" if key else f" (mean of both {err_both(bone):.2f} mm)"
        tf = Transform(registrationName=f"{bone}_{tag}{err}", Input=rd)
        tf.Transform.Rotate = list(ang)
        tf.Transform.Translate = trans.tolist()
        disp = Show(tf, view)
        disp.ColorArrayName = ["POINTS", ""]
        disp.AmbientColor = col; disp.DiffuseColor = col
        disp.Opacity = 0.75
        Hide(rd, view)
        if tag == "true":     # check the transform: true bone centred at (i*step,0,0), long axis on z
            q = vtk_to_numpy(sm.Fetch(tf).GetPoints().GetData())
            ev = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]
            print(bone, round(err_both(bone), 2), "centre", np.round(q.mean(0), 1), "long axis", np.round(ev, 3))
cx, cz = (per_row - 1) * step / 2, -((len(bones) - 1) // per_row) * hstep / 2
view.CameraViewUp = [0, 0, 1]; view.CameraPosition = [cx, -10 * step, cz]
view.CameraFocalPoint = [cx, 0, cz]; view.ResetCamera()
tag = {"all": "all", "best": "5_best", "worst": "5_worst"}.get(mode, "5_random")
out = base / f"{base.parent.name}_{tag}_{base.name}.pvsm"
SaveState(str(out)); print("saved", out)
if len(args) > 2:
    SaveScreenshot(args[2], view, ImageResolution=[1600, 800])
