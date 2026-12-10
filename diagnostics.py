"""
Correspondence diagnostics of one optimized ShapeWorks model: numbers behind what is seen in
Studio's PCA view, so that manual tuning decisions can be documented.

1. Spacing (are particles evenly distributed?)
   Per subject, the distance of every particle to its nearest neighbour particle.
   spacing_cv        coefficient of variation (std / mean) of those distances, mean over subjects.
                     0 = perfectly even. Large -> clumps and holes.
   spacing_min_ratio smallest / median nearest-neighbour distance, worst subject (clumping).

2. Mode smoothness (do particles move anatomically along the PCA modes?)
   For mode m, the displacement of every particle at +2 SD: d_p = 2 sqrt(lambda_m) v_p.
   A particle that moves very differently from its neighbours on the mean shape (8 nearest)
   is what looks "unanatomical" in Studio:
     rough_p = |d_p - mean of the neighbours' d| / max(mean of the neighbours' |d|, median_p |d_p|)
     i.e. relative to the local motion: 0.5 = the particle's motion differs from its
     neighbourhood's by half of what that neighbourhood moves.
   mode<m>_rough_mean, _p95   mean and 95th percentile over particles
   mode<m>_rough_frac         fraction of particles with rough_p > rough_threshold (0.5)
   mode<m>_travel_max         max_p |d_p| / median_p |d_p| (how much more the fastest particle moves)

3. Normals (do particles flip sides on thin structures?)
   Surface normal at every particle (nearest vertex of the subject's groomed mesh) compared with the
   mean direction over subjects. normal_flip_frac: fraction of (subject, particle) pairs whose normal
   is more than 90 deg from the mean direction; normal_dev_deg_mean: mean angle.

4. Regions: all of the above restricted to particles within radius_mm of a landmark on the mean
   shape (e.g. femoral head around FHC, medial malleolus around MM), prefixed with the region name.

Output (into out_dir): diagnostics.json (summary), diagnostics_particles.csv (per particle),
mean_particles_diag.vtk (point cloud with all per-particle values, opens in ParaView),
diag_modes.png and diag_spacing_normals.png (quick views of the mean shape, coloured).

Standalone:  python diagnostics.py <project.swproj> [--config configs/femur.json] [--out dir]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import recon_eval

DEFAULTS = {
    "n_modes": 3,
    "neighbors": 8,
    "rough_threshold": 0.5,
    "regions": {},     # {"femoral_head": {"landmark": "FHC", "radius_mm": 35}}
    "plots": True,
}


def _vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = points[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # area weighted
    vn = np.zeros_like(points)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def _summ(prefix: str, sel: np.ndarray, per: dict, n_modes: int, thr: float) -> dict:
    """Summary numbers over the particles in sel (boolean mask)."""
    out = {f"{prefix}n_particles": int(sel.sum())}
    if not sel.any():
        return out
    out[f"{prefix}spacing_cv"] = float(np.mean(per["spacing_cv_subject_particle"][:, sel].std(1)
                                               / per["spacing_cv_subject_particle"][:, sel].mean(1)))
    for m in range(n_modes):
        r = per[f"mode{m + 1}_rough"][sel]
        out[f"{prefix}mode{m + 1}_rough_mean"] = float(r.mean())
        out[f"{prefix}mode{m + 1}_rough_p95"] = float(np.percentile(r, 95))
        out[f"{prefix}mode{m + 1}_rough_frac"] = float((r > thr).mean())
        out[f"{prefix}mode{m + 1}_travel_max"] = float(per[f"mode{m + 1}_travel"][sel].max())
    if "normal_dev_deg" in per:
        dev = per["normal_dev_subject_particle"][:, sel]
        out[f"{prefix}normal_flip_frac"] = float((dev > 90).mean())
        out[f"{prefix}normal_dev_deg_mean"] = float(dev.mean())
    return out


def diagnose(proj_file, out_dir=None, landmark_names=None, recon_code_dir=None, **kw) -> dict:
    s = dict(DEFAULTS)
    s.update({k: v for k, v in kw.items() if v is not None})
    w = recon_eval.wp5(recon_code_dir or recon_eval.DEFAULTS["code_dir"])
    subjects, _ = w.io.read_project(Path(proj_file))
    X = np.stack([s_.load_world_particles() for s_ in subjects])     # (S, N, 3)
    S, N, _ = X.shape
    mean = X.mean(0)
    k = min(s["neighbors"], N - 1)
    nbr = cKDTree(mean).query(mean, k=k + 1)[1][:, 1:]               # (N, k) neighbours on mean shape

    per: dict = {}
    # 1. spacing
    nn = np.stack([cKDTree(x).query(x, k=2)[0][:, 1] for x in X])     # (S, N)
    per["spacing_cv_subject_particle"] = nn
    per["nn_dist_mean"] = nn.mean(0)
    per["nn_dist_rel_sd"] = nn.std(0) / nn.mean(0)                     # same particle across subjects
    spacing_min_ratio = float(min((d.min() / np.median(d)) for d in nn))

    # 2. modes
    Y = (X - mean).reshape(S, -1)
    _, sv, vt = np.linalg.svd(Y, full_matrices=False)
    ev = sv ** 2 / (S - 1)
    n_modes = min(s["n_modes"], len(ev))
    for m in range(n_modes):
        d = (2 * np.sqrt(ev[m]) * vt[m]).reshape(N, 3)
        mag = np.linalg.norm(d, axis=1)
        med = np.median(mag)
        per[f"mode{m + 1}_disp_mm"] = mag
        per[f"mode{m + 1}_disp_vec"] = d
        per[f"mode{m + 1}_travel"] = mag / med
        # deviation from the neighbours' motion, relative to how much that neighbourhood moves
        # (at least the median motion), so a region that just moves a lot is not flagged
        local = np.maximum(np.linalg.norm(d[nbr], axis=2).mean(1), med)
        per[f"mode{m + 1}_rough"] = np.linalg.norm(d - d[nbr].mean(1), axis=1) / local

    # 3. normals at the particles, from the groomed meshes (local frame = particle local frame)
    try:
        normals = []
        for subj in subjects:
            mesh = w.mesh.read_vtk(subj.groomed)
            vn = _vertex_normals(mesh.points, mesh.faces)
            loc = w.io.read_particles(subj.local_particles)
            idx = cKDTree(mesh.points).query(loc)[1]
            R = subj.local_to_world[:3, :3]
            n = vn[idx] @ R.T
            normals.append(n / np.linalg.norm(n, axis=1, keepdims=True))
        normals = np.stack(normals)                                     # (S, N, 3)
        nm = normals.mean(0)
        nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-12)
        dev = np.degrees(np.arccos(np.clip(np.einsum("snc,nc->sn", normals, nm), -1, 1)))
        per["normal_dev_subject_particle"] = dev
        per["normal_dev_deg"] = dev.mean(0)
        per["normal_flip_frac"] = (dev > 90).mean(0)
    except Exception as e:  # noqa: BLE001 - normals are optional
        print(f"  diagnostics: normals skipped ({e})")

    summary = {"diag_spacing_min_ratio": spacing_min_ratio}
    summary.update(_summ("diag_", np.ones(N, bool), per, n_modes, s["rough_threshold"]))
    summary["diag_eigenvalues_top"] = [float(x) for x in ev[:n_modes]]

    # 4. regions around landmarks
    regions = {}
    if s["regions"]:
        lm = np.stack([w.io.apply_transform(subj.local_to_world, w.io.read_particles(subj.landmarks_file))
                       for subj in subjects]).mean(0)
        names = list(landmark_names or [])
        for rname, spec in s["regions"].items():
            if spec["landmark"] not in names:
                print(f"  diagnostics: region {rname}: landmark {spec['landmark']} unknown, skipped")
                continue
            c = lm[names.index(spec["landmark"])]
            sel = np.linalg.norm(mean - c, axis=1) <= spec["radius_mm"]
            regions[rname] = sel
            summary.update(_summ(f"diag_{rname}_", sel, per, n_modes, s["rough_threshold"]))

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "diagnostics.json").write_text(json.dumps(summary, indent=2))
        cols = {k: v for k, v in per.items() if np.ndim(v) == 1}  # per-particle scalars only
        for rname, sel in regions.items():
            cols[f"region_{rname}"] = sel.astype(int)
        with open(out_dir / "diagnostics_particles.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["particle", "x", "y", "z"] + list(cols))
            for p in range(N):
                wr.writerow([p, *np.round(mean[p], 4)] + [round(float(cols[c][p]), 5) for c in cols])
        _write_vtk_points(out_dir / "mean_particles_diag.vtk", mean, cols)
        if s["plots"]:
            _plots(out_dir, mean, per, n_modes, s["rough_threshold"], regions)
    return summary


def _write_vtk_points(path: Path, pts: np.ndarray, arrays: dict) -> None:
    n = len(pts)
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 4.2\nparticle diagnostics\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {n} float\n")
        np.savetxt(f, pts, fmt="%.5f")
        f.write(f"VERTICES {n} {2 * n}\n")
        np.savetxt(f, np.c_[np.ones(n, int), np.arange(n)], fmt="%d")
        f.write(f"POINT_DATA {n}\n")
        for name, v in arrays.items():
            f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            np.savetxt(f, np.asarray(v, float), fmt="%.5g")


def _views(pts):
    """Two orthogonal views along the two smallest principal axes (bone long axis kept vertical)."""
    c = pts - pts.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    long_ax = vt[0]
    return [(c @ vt[1], c @ long_ax, "front"), (c @ vt[2], c @ long_ax, "side"),
            (-c @ vt[1], c @ long_ax, "back"), (-c @ vt[2], c @ long_ax, "other side")], c, vt


def _scatter_row(axes, pts, values, vmax, title, cmap="viridis", flag=None):
    views, c, vt = _views(pts)
    for ax, (u, v, name) in zip(axes, views):
        depth = c @ np.cross(vt[0], vt[1]) if name in ("front", "back") else c @ vt[1]
        order = np.argsort(depth if name in ("front", "other side") else -depth)
        sc = ax.scatter(u[order], v[order], c=np.asarray(values)[order], s=10, cmap=cmap, vmin=0, vmax=vmax)
        if flag is not None and flag.any():
            ax.scatter(u[flag], v[flag], s=28, facecolors="none", edgecolors="red", linewidths=0.8)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{title} - {name}", fontsize=8)
    return sc


def _plots(out_dir, mean, per, n_modes, thr, regions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # zoom on each region: roughness colour + projected +2 SD displacement arrows
    for rname, sel in regions.items():
        if sel.sum() < 3:
            continue
        fig, axes = plt.subplots(n_modes, 4, figsize=(16, 4.3 * n_modes), squeeze=False)
        _, c_all, vt = _views(mean)
        c = c_all[sel]
        for m in range(n_modes):
            r = per[f"mode{m + 1}_rough"][sel]
            d = per[f"mode{m + 1}_disp_vec"][sel]
            for ax, (a, b, name) in zip(axes[m], [(vt[1], vt[0], "front"), (vt[2], vt[0], "side"),
                                                  (-vt[1], vt[0], "back"), (-vt[2], vt[0], "other side")]):
                sc = ax.scatter(c @ a, c @ b, c=r, s=22, cmap="magma", vmin=0, vmax=max(1.0, r.max()))
                ext = np.ptp(np.r_[c @ a, c @ b])
                sc_arrow = max(np.linalg.norm(d, axis=1).max() / (0.12 * ext), 1e-9)  # longest = 12 %
                ax.quiver(c @ a, c @ b, d @ a, d @ b, angles="xy", scale_units="xy", scale=sc_arrow,
                          width=0.004, color="tab:cyan")
                ax.scatter((c @ a)[r > thr], (c @ b)[r > thr], s=50, facecolors="none", edgecolors="red")
                ax.set_aspect("equal")
                u, v = c @ a, c @ b
                pad = 0.15 * ext
                ax.set_xlim(u.min() - pad, u.max() + pad); ax.set_ylim(v.min() - pad, v.max() + pad)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{rname} mode {m + 1} - {name} (arrows x{1 / sc_arrow:.2f})", fontsize=8)
            fig.colorbar(sc, ax=axes[m].tolist(), shrink=0.7, label="roughness")
        fig.suptitle(f"{rname}: arrows = particle motion from mean to +2 SD (projected; scaled so the longest is 12 % of the view); "
                     f"colour = roughness, red circles > {thr}", fontsize=10)
        fig.savefig(out_dir / f"diag_region_{rname}.png", dpi=100)
        plt.close(fig)

    fig, axes = plt.subplots(n_modes, 4, figsize=(12, 8 * n_modes), squeeze=False)
    for m in range(n_modes):
        r = per[f"mode{m + 1}_rough"]
        sc = _scatter_row(axes[m], mean, r, max(1.0, np.percentile(r, 99)),
                          f"mode {m + 1} roughness", "magma", flag=r > thr)
        fig.colorbar(sc, ax=axes[m].tolist(), shrink=0.6, label="roughness (rel. to local motion)")
    fig.suptitle(f"Mode roughness at +2 SD (red circles: > {thr})", fontsize=10)
    fig.savefig(out_dir / "diag_modes.png", dpi=110)
    plt.close(fig)

    rows = [("nn_dist_rel_sd", "spacing: rel. SD of NN distance across subjects", "viridis", None)]
    if "normal_dev_deg" in per:
        rows.append(("normal_dev_deg", "normal deviation from mean (deg)", "inferno", 180))
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 8 * len(rows)), squeeze=False)
    for i, (key, title, cmap, vmax) in enumerate(rows):
        v = per[key]
        flag = per["normal_flip_frac"] > 0 if key == "normal_dev_deg" else None
        sc = _scatter_row(axes[i], mean, v, vmax or np.percentile(v, 99), title, cmap, flag=flag)
        fig.colorbar(sc, ax=axes[i].tolist(), shrink=0.6)
    fig.suptitle("Spacing and normals (red circles: particle flips in at least one subject)", fontsize=10)
    fig.savefig(out_dir / "diag_spacing_normals.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("--config", type=Path, default=None, help="for 'diagnostics' settings and landmark names")
    ap.add_argument("--out", type=Path, default=None, help="default: <project folder>/diag")
    args = ap.parse_args(argv)
    sec, names, code_dir = {}, None, None
    if args.config:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        sec = cfg.get("diagnostics", {})
        code_dir = recon_eval.settings(cfg.get("reconstruction", {}), args.config.resolve().parent)["code_dir"]
        src = (args.config.resolve().parent / cfg["source_dir"]).resolve()
        names = [l.split(":")[0].strip() for l in (src / "landmark_names.txt").read_text().splitlines() if l.strip()]
    res = diagnose(args.project, args.out or args.project.parent / "diag", names, code_dir, **sec)
    for k, v in res.items():
        print(f"{k:45s} {v if not isinstance(v, float) else round(v, 4)}")


if __name__ == "__main__":
    main()
