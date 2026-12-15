# ShapeWorks optimize-parameter search (tibia and femur)

Python: `C:\Users\Murat Berk\.conda\envs\shapeworks\python.exe` (ShapeWorks 6.7, optuna installed).

## Long unattended runs (Linux PC): `batch.py`

`batch.py` runs a job file (`jobs/*.json`) with several tasks at a time, waits for dependencies,
skips finished tasks (an interrupted batch continues) and summarizes at the end. In PyCharm: set
`JOB_FILE` at the top of `batch.py` (default `jobs/night6.json`) and press Run, or
`python batch.py jobs/night6.json`. Job types: `variant`, `grid`, `factorial` (all combinations),
`kfold`, `external`, `search` - see the docstring of `batch.py`. A factor key joined with `+` sets several
parameters to the same value (`"iterations_per_split+optimization_iterations"` -> `it8000`).
`jobs/smoke.json` is a 10-minute test. A variant whose `result.json` says it failed is run again.

`jobs/night1.json` (45 tasks, 3 at a time, 2.2 h on the Linux PC): per bone the defaults and round-3
base, a 2x2x2x2 factorial (relative weighting x optimization iterations x multiscale x initial
relative weighting), the base at 512 and 1024 particles, a 5-fold held-out test of defaults vs the
base at 512 particles; the external VSD test for three tibia models.

`jobs/night2.json` (69 tasks, 3 at a time, estimated 18-22 h): variations around R052/R054
(512 particles, initial relative weighting 0.05, regularization 1000 -> 10) as a 4x4x2 factorial per
bone: relative weighting {6, 8, 12, 16} x iterations {6000, 8000, 12000, 16000} (iterations per
split = optimization iterations) x multiscale {off, on} -> `f10_rw8_it8000_ms0` etc.
`rw8_it8000_ms0` repeats R052/R054 on the Linux machine. Femur: 5-fold held-out test of
rw8/it8000, rw6/it6000, rw16/it16000 and rw8/it8000 with multiscale. Tibia: VSD test of all 32.

`jobs/night3.json` (20 tasks, 3 at a time, estimated 10-14 h; needs the night2 results in `runs/`):
- tibia 5-fold held-out test of `t10_rw8_it8000_ms0` (R054 settings),
- learning curve (`learning_curve.py`) for both bones with the R052/R054 settings: 8 repeats, each
  with 5 random test bones and nested training sets of 5, 8, 12, 16, 20, 23 bones (tibia: also the
  26 VSD bones) -> `runs/<bone>_learning/learning_summary.csv`, `learning_curve.png`,
- landmark study (`landmark_study.py`) on models that never saw the test bones (femur fold models,
  tibia fold models, tibia full model + VSD): landmark placement noise, leave one landmark out,
  backward elimination, and landmark weighting (uniform / reliability = inverse placement variance /
  learned on the training bones) -> `runs/<bone>_landmarks/<label>/summary.txt` and plots.
Both scripts can also be run alone (see their docstrings); `landmark_study.py` takes 30-60 min per
study and also runs on Windows.

`jobs/night4.json` (15 tasks, 3 at a time, estimated 13-16 h): the mixed tibia data set.
`make_mixed_dataset.py` aligns the 26 VSD tibias rigidly by their landmarks onto the Keast reference
(the same alignment as data_aligned_tibia_R) and writes all 56 bones to `../data_aligned_tibia_mix_R`
(config `configs/tibiamix.json`, outputs under `runs/tibiamix_*`). All runs use the R054 settings.
- 5-fold over all 56 tibias -> held-out error of Keast and VSD bones from a mixed model,
- `keast_plus_vsd`: the 30 Keast bones + 0/3/6/10/15/21 VSD bones, tested on 5 held-out VSD bones
  (6 repeats) -> how many bones of the new data set are needed,
- `vsd_only`: 5-21 VSD bones only, on the same test bones (same seeds) -> do the Keast bones help or
  hurt for VSD bones,
- landmark study on the mixed fold models.

`jobs/night5.json` (12 tasks, 10 at a time, estimated 3-5 h, no ShapeWorks; needs the night2 femur
and night4 tibiamix k-fold results in `runs/`): preoperative landmarks (`preop_landmarks.py`).
Only landmarks reachable before surgery: femur ME, LE (palpable) + FHC (kinematic, functional hip
centre); tibia MM, MC, TT (palpable). Also tested with one extra, unreliable landmark (femur GT under
thick soft tissue, tibia LC only reachable at its tip next to the fibula). On the femur fold models
(R052 settings, 28 bones) and the mixed tibia fold models (R054, 56 bones, Keast and VSD reported
separately), at lambda 0.3-300:
- exact landmarks (CT positions) for `all`, `preop`, `preop_GT`/`preop_LC`,
- the same noise on every landmark (2.5-10 mm 3D RMS),
- realistic noise (5 mm palpable, 5 mm kinematic; `--sigma-palpable`, `--sigma-kinematic`),
- preop + GT/LC with the extra landmark's error from 0 to 20 mm, uniform and inverse-variance
  weights -> up to which error the extra landmark still helps.
One task per fold, then a summary task -> `runs/<bone>_preop/<kfold label>/summary.txt`,
`lambda.png`, `extra.png`. The 10 workers each use 2 BLAS threads; lower `workers` on a small PC.

`jobs/night6.json` (24 tasks, 6 at a time, estimated 10-13 h, needs Optuna): the automatic search
again (`run_param_search.py`), with configs `configs/femur_v6.json` and `configs/tibia_v6.json`
(28 femurs, 30 Keast tibias; outputs `runs/<bone>_R_v6` and `runs/<bone>_R_v6_stageB`).
Searched: relative weighting, initial relative weighting, starting regularization (fraction of the
largest covariance eigenvalue), end/start regularization ratio, iterations per split and
optimization iterations (1000-8000 each), use_landmarks. Fixed off: normals (no particle normal
flips in our diagnostics), multiscale (no gain in the 16 paired night2 comparisons per bone, 1.7x
slower), Procrustes. Score: LOO reconstruction error at lambda 10; all other metrics are logged too.
- stage A at 128 particles: 3 processes per bone share one Optuna study for 6 h; the first 100
  trials (all workers together, trial 0 = ShapeWorks defaults) are purely random, then TPE
  (with constant liar so parallel workers do not propose the same point),
- the best 12 re-run at 256 particles (3 processes), the best 5 of those at 512 (5 processes),
  the best of those at 1024 (`--rank-from`: each step is ranked by the previous one).
`trials.csv` of stage A (random part) shows how the metrics vary with the parameters; the stage-B
table shows how they change with the particle count. A finished stage-A worker or step writes a
`*.done.json`, so an interrupted batch continues with what is missing (an unfinished stage-A worker
starts a new 6 h block). Check the CPU load in the first minutes; lower `workers` in the job file
(and per search) on a smaller PC.

Project files are named after their folder (`f10_rw8_it8000_ms0/f10_rw8_it8000_ms0.swproj`, k-fold
models `<label>_fold<i>.swproj`), so they can be told apart in Studio. `rename_projects.py` renames
old `trial.swproj` files the same way; the scripts read both names.

Results: `runs/batches/<job>/variants_summary.csv`, `status.json`, `logs/`. To inspect a model in
Studio, copy the whole `runs/<bone>_R_manual` folder to the Windows PC (paths inside are relative).
Parallel tasks on the same bone share groom caches and pilot runs through file locks.

## Held-out tests (final comparison only, never for tuning)

**K-fold held-out (`kfold_eval.py`)**: for each fold, ShapeWorks optimize is re-run without the fold;
its bones are reconstructed from their landmarks and compared with their groomed meshes. Unlike the
LOO above, the held-out bones never influence the correspondence. Same folds for all candidates
(seed 0), so `--compare` gives paired differences with a 95 % CI per candidate.

```
python kfold_eval.py --config configs/femur.json --candidates defaults f03_rw_5 --particles 512
python kfold_eval.py --config configs/femur.json --compare
```

**External tibia test (`external_test.py`)**: the 26 VSD right tibias in `../Tibia_R_vsd_for_testing`
(`external_test.dir` in `configs/tibia.json`), groomed with the training groom settings, reconstructed
from their 8 landmarks by a model built from all training tibias. `landmark_qc.csv` checks each test
bone's landmarks (distance to its surface, inter-landmark distances vs the training set).
Reconstructed meshes are saved as STL. Caveat: training (Keast et al.) and test (VSD) come from
different sources, so the error includes the dataset difference.

```
python external_test.py --config configs/tibia.json --models t01_defaults t03_rw_5
```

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
- Results: `runs/<bone>_R_manual/trials/<name>/` (`<name>.swproj` for Studio, `diag/*.png`, `recon/`).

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

Standalone: `python diagnostics.py <project.swproj> --config configs/femur.json`.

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
- `best_trial.json` points to the best trial's `.swproj` (opens in ShapeWorks Studio).
- Grooms are cached in `groom_cache/`.

Caveat: with `use_landmarks=true` ShapeWorks starts particles at the landmarks, so the landmark
transfer error is somewhat optimistic for those trials (the first L particles are excluded).
