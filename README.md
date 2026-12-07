# ShapeWorks optimize-parameter search (tibia and femur)

Python: `C:\Users\Murat Berk\.conda\envs\shapeworks\python.exe` (ShapeWorks 6.7, optuna installed).

## How to run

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
- Stage A uses 128 particles. Searched: initial relative weighting, relative weighting,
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

`1.0 x generalization + 0.5 x specificity + 0.25 x landmark transfer + 15 x (1 - compactness_5modes)`,
all distances in mm, computed after a rigid (no scaling) Procrustes alignment of the local particles.

## Results

- `runs/<bone>_R_v4/trials.csv` (stage A) and `runs/<bone>_R_v4_stageB/trials.csv` (stage B):
  one row per trial with all parameters, derived regularization values and metrics.
- `best_trial.json` points to the best `trial.swproj` (opens in ShapeWorks Studio).
- Grooms are cached in `groom_cache/`.

Caveat: with `use_landmarks=true` ShapeWorks starts particles at the landmarks, so the landmark
transfer error is somewhat optimistic for those trials (the first L particles are excluded).
