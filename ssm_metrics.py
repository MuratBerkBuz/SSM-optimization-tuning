"""
Quality metrics for an optimized ShapeWorks correspondence model.

All trials are evaluated in the same frame: the *local* particles (which live in the
original mesh / landmark coordinate system) are rigidly aligned with our own generalized
Procrustes analysis (no scaling). That way metrics stay comparable even when the search
toggles ShapeWorks' own Procrustes / scaling options.

Metrics
-------
compactness_K        cumulative variance fraction captured by the first K PCA modes (higher = better)
modes_for_95pct      number of modes needed to explain 95 % of the variance (lower = better)
generalization_K_mm  leave-one-out reconstruction error with K modes, ShapeWorks implementation (lower = better)
specificity_K_mm     distance of random model samples to closest training shape, ShapeWorks (lower = better)
landmark_transfer_mm Anatomical landmark consistency: a landmark of subject j is encoded via its
                     k nearest particles (+ offset) and decoded on subject i; error is the distance to
                     subject i's manually picked landmark, averaged over all i != j (lower = better).
                     This is the metric that guards against "compact but anatomically wrong"
                     correspondences, and it is in mm, so it is easy to interpret.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_points(path: Path) -> np.ndarray:
    return np.loadtxt(path, ndmin=2)[:, :3]


def write_points(path: Path, pts: np.ndarray) -> None:
    np.savetxt(path, pts, fmt="%.6f")


def _kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rotation R minimizing ||src @ R.T - dst|| for centered point sets."""
    h = src.T @ dst
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    corr = np.diag([1.0, 1.0, d])
    return vt.T @ corr @ u.T


def gpa_rigid(shapes: np.ndarray, iters: int = 20, tol: float = 1e-6):
    """Generalized Procrustes alignment (rotation + translation, no scaling).

    shapes: (S, P, 3). Returns aligned shapes, rotations (S,3,3), and per-shape centroids,
    so that aligned = (x - centroid) @ R.T
    """
    centroids = shapes.mean(axis=1, keepdims=True)
    x = shapes - centroids
    rots = np.repeat(np.eye(3)[None], len(shapes), axis=0)
    mean = x[0].copy()
    aligned = x.copy()
    for _ in range(iters):
        for s in range(len(x)):
            rots[s] = _kabsch(x[s], mean)
            aligned[s] = x[s] @ rots[s].T
        new_mean = aligned.mean(axis=0)
        if np.linalg.norm(new_mean - mean) / (np.linalg.norm(mean) + 1e-12) < tol:
            mean = new_mean
            break
        mean = new_mean
    return aligned, rots, centroids[:, 0, :]


def pca_variance(aligned: np.ndarray) -> np.ndarray:
    data = aligned.reshape(len(aligned), -1)
    data = data - data.mean(axis=0)
    sv = np.linalg.svd(data, compute_uv=False)
    var = sv ** 2
    return var / var.sum()


def landmark_transfer_error(aligned: np.ndarray, landmarks_aligned: np.ndarray,
                            k: int = 4, exclude_first: int = 0):
    """See module docstring. Returns (mean error mm, per-landmark mean error mm)."""
    n_sub, n_pts, _ = aligned.shape
    n_lm = landmarks_aligned.shape[1]
    allowed = np.arange(exclude_first, n_pts)
    k = min(k, len(allowed))
    errs = np.zeros((n_lm, n_sub, n_sub - 1))
    for l in range(n_lm):
        for j in range(n_sub):
            lmj = landmarks_aligned[j, l]
            pj = aligned[j, allowed]
            d = np.linalg.norm(pj - lmj, axis=1)
            nn = np.argsort(d)[:k]
            w = 1.0 / (d[nn] + 1e-6)
            w /= w.sum()
            idx = allowed[nn]
            anchor_j = (w[:, None] * aligned[j, idx]).sum(axis=0)
            offset = lmj - anchor_j
            c = 0
            for i in range(n_sub):
                if i == j:
                    continue
                pred = (w[:, None] * aligned[i, idx]).sum(axis=0) + offset
                errs[l, j, c] = np.linalg.norm(pred - landmarks_aligned[i, l])
                c += 1
    per_lm = errs.reshape(n_lm, -1).mean(axis=1)
    return float(per_lm.mean()), per_lm


def evaluate(result_files: list[dict], eval_dir: Path, n_modes: int,
             landmark_names: list[str] | None = None, use_landmarks_in_opt: bool = False,
             lm_k: int = 4, compute_sw_metrics: bool = True) -> dict:
    import shapeworks as sw  # imported lazily: only needed for generalization/specificity

    eval_dir.mkdir(parents=True, exist_ok=True)
    shapes = np.stack([read_points(r["local"]) for r in result_files])
    if not np.all(np.isfinite(shapes)):
        raise RuntimeError("Particles contain NaN/inf")
    n_sub, n_pts, _ = shapes.shape
    n_modes = max(1, min(n_modes, n_sub - 2))

    aligned, rots, cents = gpa_rigid(shapes)
    var = pca_variance(aligned)
    cum = np.cumsum(var)

    metrics: dict = {
        "n_subjects": n_sub,
        "n_particles": n_pts,
        "eval_modes": n_modes,
        "compactness_K": float(cum[n_modes - 1]),
        "modes_for_95pct": int(np.searchsorted(cum, 0.95) + 1),
    }

    if compute_sw_metrics:
        files = []
        for r, pts in zip(result_files, aligned):
            fn = eval_dir / f"{r['name']}_gpa.particles"
            write_points(fn, pts)
            files.append(str(fn))
        ps = sw.ParticleSystem(files)
        metrics["generalization_K_mm"] = float(sw.ShapeEvaluation.ComputeGeneralization(ps, n_modes))
        metrics["specificity_K_mm"] = float(sw.ShapeEvaluation.ComputeSpecificity(ps, n_modes))

    has_lm = all(r["landmarks"] is not None and Path(r["landmarks"]).exists() for r in result_files)
    if has_lm:
        lms = [read_points(r["landmarks"]) for r in result_files]
        if len({len(x) for x in lms}) == 1:
            lms = np.stack(lms)
            lms_al = np.einsum("slc,sdc->sld", lms - cents[:, None, :], rots)
            # With use_landmarks=true ShapeWorks initializes the first L particles at the landmarks,
            # so they are excluded to keep the metric honest.
            excl = lms.shape[1] if use_landmarks_in_opt else 0
            mean_err, per_lm = landmark_transfer_error(aligned, lms_al, k=lm_k, exclude_first=excl)
            metrics["landmark_transfer_mm"] = mean_err
            names = landmark_names or [f"L{i}" for i in range(len(per_lm))]
            for name, e in zip(names, per_lm):
                metrics[f"lm_{name}_mm"] = float(e)
    return metrics
