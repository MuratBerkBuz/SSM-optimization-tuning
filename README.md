# ShapeWorks optimize-parameter search (tibia and femur)

Python: `C:\Users\Murat Berk\.conda\envs\shapeworks\python.exe` (ShapeWorks 6.7, optuna installed).

## Manual, diagnosis-driven tuning (main method from v6 on)

The automatic searches (v4, v5) picked winners largely by chance and produced models whose PCA modes
move particles unanatomically. Tuning is now done by hand, following the ShapeWorks tips: look at a
model, name the problem, change the parameter that addresses it, compare with the base.

```
python run_variant.py --config configs/femur.json --name f01_defaults --base defaults --note "start"
python run_variant.py --config configs/femur.json --name f02_init3000 --base f01_defaults --set iterations_per_split=3000 --note "uneven spacing on the head"
python run_variant.py --config configs/femur.json --name f03_rw --base f02_init3000 --grid relative_weighting=2,5,10 --note "head modes rough"
python run_variant.py --config configs/femur.json --summary
```

- `defaults` = ShapeWorks defaults at 256 particles with regularization 5 % of the largest eigenvalue
  (`"manual"` in the config).
- Every variant is evaluated with the model metrics, the LOO reconstruction and the diagnostics,
  printed next to its base with (+)/(-) per metric, and appended to `runs/<bone>_R_manual/tuning_log.md`.
  Write what you saw in Studio under "observation / decision" there: that file documents the tuning.
- Results: `runs/<bone>_R_manual/trials/<name>/` (`trial.swproj` for Studio, `diag/*.png`, `recon/`).

ShapeWorks tips → what to change:

| problem seen | diagnostic | try |
|---|---|---|
| particles unevenly distributed | `spacing CV` high, `spacing min/median` low, spacing picture | more `iterations_per_split`, then lower `relative_weighting` |
| bad correspondence / particles move unanatomically | mode roughness, `diag_region_*.png` arrows | higher `relative_weighting` |
| particles flip sides on thin structures | `normal flips` | `use_normals=1` (with `normals_strength`) |
| noisy modes | mode roughness in all regions | higher regularization (`starting_regularization_frac`) |

### Diagnostics (`diagnostics.py`)

Per model, in `diag/`: `diagnostics.json`, `diagnostics_particles.csv`, `mean_particles_diag.vtk`
(ParaView), `diag_modes.png`, `diag_spacing_normals.png`, `diag_region_<region>.png`.

- **spacing CV**: per subject, the coefficient of variation of each particle's nearest-neighbour
  distance (0 = perfectly even); `spacing min/median`: worst clumping.
- **mode roughness**: displacement of each particle at +2 SD of a mode compared with the mean
  displacement of its 8 neighbours on the mean shape, relative to how much that neighbourhood moves.
  0.5 = the particle's motion differs from its neighbourhood's by half of the neighbourhood's motion.
  This is the "particles travelling unanatomically" seen in Studio. Red circles in the pictures: > 0.5.
- **normal flips**: fraction of (subject, particle) pairs whose surface normal is > 90 deg from the
  mean normal of that particle.
- **regions** (`"diagnostics"` → `"regions"` in the config): the same numbers for the particles within
  a radius of a landmark: femur `femoral_head` (FHC, 35 mm), tibia `medial_malleolus` (MM, 25 mm).
  `diag_region_*.png` zooms in, with arrows for the motion along each mode.

Standalone: `python diagnostics.py <trial.swproj> --config configs/femur.json`.

## How to run the automatic search (v4/v5, kept for reference)

1. **Stage A (search):** double-click `start_search.bat` or run `start_search.bat 8` (hours, default 12).
   Opens one window per bone. Re-running continues the same studies.
2. **Stage B (scale up):** after stage A, run `start_stage_b.bat`. It re-runs the `top_n` best
   stage-A trials at the particle counts in `"stage_b"` (default: best 5 at 512 and 1024).

Single commands (from this folder):

```
python run_param_search.py --config configs/tibia.json --smoke               # ~30 s test, stage A
python run_param_search.py --config configs/tibia.json --smoke --stage B     # test, stage B
python run_param_search.py --config configs/tibia.json --timeout-hours 8     # stage A
python run_param_search.py --config configs/tibia.json --stage B --top 5 --particles 512 1024
```

## What is fixed and what is searched (`configs/*.json`)

- Subjects are read from `source_dir` (`<name>.stl` + `<name>_landmarks.particles`, names in `landmark_names.txt`).
- Groom is fixed: no alignment (data pre-aligned), no reflection, fill holes, Laplacian smoothing
  (30 iterations, relaxation 0.25), remesh 75 % with adaptivity 0.5.
- Fixed off: Procrustes (no misalignment left; scaling would remove size), normals (for thin
  structures only), geodesic distances.
- Stage A uses 256 particles (v4: 128). Searched: initial relative weighting, relative weighting,
  regularization, iterations per split, optimization iterations, use_landmarks, multiscale.
- Regularization is searched relative to the data, as ShapeWorks recommends (start ~5 % of the
  largest covariance eigenvalue, end ~start/10):
  `starting_regularization = starting_regularization_frac x largest eigenvalue`,
  `ending_regularization = starting_regularization / regularization_ratio`.
  The largest eigenvalue is measured once per particle count by a pilot run with ShapeWorks
  defaults (`pilot_params`) and stored in `runs/<study>/reference_eigenvalues.json`.
  It grows with the particle count, so stage B recomputes the absolute values for 512 / 1024.
- Trial 0 = ShapeWorks defaults with the documented regularization (5 %, ratio 10).
- Early stopping is not used: ShapeWorks 6.7 disables it unless fixed shapes are present.

## Score (lower is better)

From v5 (`<bone>_R_v5_recon`) the score is the **leave-one-out reconstruction error**
`recon_surf_mean_mm` (`objective_weights` in the config). The model metrics below are still computed
and stored for comparison, with weight 0.

v4 score: `1.0 x generalization + 0.5 x specificity + 0.25 x landmark transfer + 15 x (1 - compactness_5modes)`,
all distances in mm, computed after a rigid (no scaling) Procrustes alignment of the local particles.
It was dropped because the search learned to make the model look compact (relative_weighting at its
upper bound, very low regularization) without making it better for reconstruction.

## Reconstruction (`recon_eval.py`, section `reconstruction` in the config)

Uses the WP5 reconstruction code (`WP5_reconstruction/code`: `ssm_io`, `ssm_model`, `mesh_tools`)
unchanged, with the procedure of `loo_validation.py --landmark-source files --pose estimate`:
for each subject, PCA from the other subjects' particles, landmark weights (12 nearest particles)
learned on the others, rigid pose + shape fit to the subject's landmarks (lambda 1, 10, 100), thin-plate-spline
warp of the training subject closest to the mean, symmetric surface distance to the subject's groomed mesh.

| column | meaning |
|---|---|
| `recon_surf_mean_mm` | mean surface distance at `primary_lambda` (10, as in the app), averaged over subjects: **the score** |
| `recon_surf_p95_mm`, `recon_hausdorff_mm`, `recon_worst_subject_mm` | tails and worst subject |
| `recon_surf_mean_lam<λ>_mm`, `recon_best_lambda` | the same for every lambda |
| `recon_oracle_mm` | warp onto the subject's own particles: the floor set by the particle count and the warp |
| `recon_mean_shape_mm` | mean shape posed from the landmarks: what the fit gains over no shape information |

Per-subject rows are in `trials/<id>/recon/recon_errors.csv`. About 40 s per model at 512 particles.

Re-score finished trials (any older study):

```
python recon_eval.py --config configs/tibia.json --csv runs/tibia_R_v4_stageB/trials.csv
python recon_eval.py --config configs/tibia.json --csv runs/tibia_R_v4/trials.csv --top 15
```

writes `recon.json` into each trial folder and `recon_ranking.csv` next to the csv.

## Results

- `runs/<bone>_R_v5_recon/trials.csv` (stage A) and `runs/<bone>_R_v5_recon_stageB/trials.csv`
  (stage B; v4 folders: old score):
  one row per trial with all parameters, derived regularization values and metrics.
- `best_trial.json` points to the best `trial.swproj` (opens in ShapeWorks Studio).
- Grooms are cached in `groom_cache/`.

Caveat: with `use_landmarks=true` ShapeWorks starts particles at the landmarks, so the landmark
transfer error is somewhat optimistic for those trials (the first L particles are excluded).
