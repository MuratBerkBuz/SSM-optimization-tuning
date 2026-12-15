"""
Two-stage hyper-parameter search for ShapeWorks optimize parameters.

Stage A (search, cheap):  Optuna TPE over the optimize parameters at a small, fixed particle
                          count (256 in the configs). Groom parameters are fixed in the config.
Stage B (scale up):       the best N stage-A parameter sets are re-run at larger particle counts
                          (e.g. 512 and 1024) and ranked again. Follows the ShapeWorks advice to
                          tune with few particles and to tune the particle count last.

Usage (from this folder, with the shapeworks conda env):
    python run_param_search.py --config configs/tibia.json --smoke          # quick test, stage A
    python run_param_search.py --config configs/tibia.json --smoke --stage B
    python run_param_search.py --config configs/tibia.json --timeout-hours 8   # stage A
    python run_param_search.py --config configs/tibia.json --stage B            # stage B
Parallel / cascade (used by batch.py "search" jobs, e.g. jobs/night6.json):
    ... --stage A --worker 1 --no-baseline --timeout-hours 6     # extra process on the same study
    ... --stage B --top 12 --particles 256 --part 2/3            # 2nd of 3 processes of one step
    ... --stage B --top 5 --particles 512 --rank-from 256        # ranked by the 256-particle results

Regularization: ShapeWorks recommends starting_regularization ~ 5 % of the largest eigenvalue of
the shape covariance and ending_regularization ~ start / 10. That eigenvalue depends on the data
and grows with the particle count, so the search samples
    starting_regularization_frac  (start = frac * largest eigenvalue)
    regularization_ratio          (end = start / ratio)
The largest eigenvalue is measured once per particle count with a "pilot" optimization that uses
ShapeWorks' default parameters (pilot_params in the config), and cached in the study folder.

Each trial: groom (cached) -> `shapeworks optimize` in its own folder -> metrics -> one score
(weighted sum, lower is better). With "reconstruction": {"enabled": true} in the config, every
model is also used for leave-one-out bone reconstruction from the landmarks with the WP5
reconstruction code (recon_eval.py); its errors (recon_surf_mean_mm, ...) can be given weights in
objective_weights like any other metric. Results: <output_dir>/<study>/trials.csv, best_trial.json,
trials/<id>/<id>.swproj (opens in ShapeWorks Studio).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sw_pipeline as pipe  # noqa: E402
import ssm_metrics  # noqa: E402
import recon_eval  # noqa: E402

try:
    import optuna
    HAVE_OPTUNA = True
except ImportError:
    HAVE_OPTUNA = False

FAILED_SCORE = 1e6
# Search parameters that are not ShapeWorks parameters: converted before writing the project.
PSEUDO_PARAMS = {"starting_regularization_frac", "regularization_ratio"}


# --------------------------------------------------------------------------- search space
class RandomTrial:
    """Minimal stand-in for optuna.Trial used when Optuna is not installed."""

    def __init__(self, number: int, seed: int):
        self.number = number
        self.rng = random.Random(seed * 100003 + number)
        self.params: dict = {}
        self.user_attrs: dict = {}

    def suggest_float(self, name, low, high, log=False, step=None):
        if log:
            v = math.exp(self.rng.uniform(math.log(low), math.log(high)))
        else:
            v = self.rng.uniform(low, high)
            if step:
                v = low + round((v - low) / step) * step
        self.params[name] = v
        return v

    def suggest_int(self, name, low, high, step=1, log=False):
        if log:
            v = int(round(math.exp(self.rng.uniform(math.log(low), math.log(high)))))
            v = low + round((v - low) / step) * step
        else:
            v = self.rng.randrange(low, high + 1, step)
        v = max(low, min(high, v))
        self.params[name] = v
        return v

    def suggest_categorical(self, name, choices):
        v = self.rng.choice(choices)
        self.params[name] = v
        return v

    def set_user_attr(self, key, value):
        self.user_attrs[key] = value


class BaselineTrial(RandomTrial):
    """Uses given values when present (same semantics as optuna's enqueue_trial)."""

    def __init__(self, number, seed, fixed: dict):
        super().__init__(number, seed)
        self.fixed = fixed

    def suggest_float(self, name, low, high, log=False, step=None):
        if name in self.fixed:
            self.params[name] = self.fixed[name]
            return self.fixed[name]
        return super().suggest_float(name, low, high, log, step)

    def suggest_int(self, name, low, high, step=1, log=False):
        if name in self.fixed:
            self.params[name] = self.fixed[name]
            return self.fixed[name]
        return super().suggest_int(name, low, high, step, log)

    def suggest_categorical(self, name, choices):
        if name in self.fixed:
            self.params[name] = self.fixed[name]
            return self.fixed[name]
        return super().suggest_categorical(name, choices)


def sample_section(trial, section: str, space: dict) -> dict:
    """Sample one section (groom / optimize) of the search space.

    Spec per parameter:
        {"fixed": value}
        {"type": "float", "low": a, "high": b, "log": bool}
        {"type": "int", "low": a, "high": b, "step": s, "log": bool}
        {"type": "categorical", "choices": [...]}
        optional "only_if": {"other_param": value_or_list} -> parameter is only sampled
            when the condition holds, otherwise "else" (or nothing) is used.
    """
    out: dict = {}
    for name, spec in space.items():
        cond = spec.get("only_if")
        if cond:
            ok = True
            for k, v in cond.items():
                allowed = v if isinstance(v, list) else [v]
                if out.get(k) not in allowed:
                    ok = False
            if not ok:
                if "else" in spec:
                    out[name] = spec["else"]
                continue
        key = f"{section}.{name}"
        if "fixed" in spec:
            out[name] = spec["fixed"]
        elif spec["type"] == "float":
            out[name] = trial.suggest_float(key, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "int":
            out[name] = trial.suggest_int(key, spec["low"], spec["high"], step=spec.get("step", 1),
                                          log=spec.get("log", False))
        elif spec["type"] == "categorical":
            out[name] = trial.suggest_categorical(key, spec["choices"])
        else:
            raise ValueError(f"Unknown spec type for {name}: {spec}")
    return out


def parse_value(s: str):
    """Turn a value read back from trials.csv into bool / int / float / str."""
    if s in ("True", "False", "true", "false"):
        return s.lower() == "true"
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


# --------------------------------------------------------------------------- objective
def score_from_metrics(m: dict, weights: dict) -> float:
    """Weighted sum, lower is better. Missing metrics with nonzero weight -> failure."""
    terms = {
        "generalization_K_mm": m.get("generalization_K_mm"),
        "specificity_K_mm": m.get("specificity_K_mm"),
        "landmark_transfer_mm": m.get("landmark_transfer_mm"),
        # compactness is a fraction in [0,1]; (1 - compactness) is the unexplained variance
        "one_minus_compactness_K": None if "compactness_K" not in m else 1.0 - m["compactness_K"],
        "modes_for_95pct": m.get("modes_for_95pct"),
    }
    s = 0.0
    for k, w in weights.items():
        if not w:
            continue
        v = terms[k] if k in terms else m.get(k)  # any other metric (e.g. recon_surf_mean_mm) by name
        if v is None:
            return FAILED_SCORE
        s += w * v
    return float(s)


def largest_eigenvalue(result_files: list[dict]) -> float:
    """Largest eigenvalue of the particle covariance (shape space, 3M dims, mm^2).

    Computed via the small N x N Gram matrix, which has the same nonzero eigenvalues.
    With Procrustes off and no groom alignment, ShapeWorks' world frame equals the local frame.
    """
    shapes = np.stack([ssm_metrics.read_points(r["local"]) for r in result_files])
    y = shapes.reshape(len(shapes), -1)
    y = y - y.mean(axis=0)
    gram = y @ y.T / (len(y) - 1)
    return float(np.linalg.eigvalsh(gram)[-1])


class Runner:
    def __init__(self, cfg: dict, smoke: bool, stage: str = "A"):
        self.cfg = cfg
        self.smoke = smoke
        self.stage = stage
        self.exe = pipe.find_shapeworks_exe(cfg.get("shapeworks_exe"))
        out_root = Path(cfg["output_dir"])
        if not out_root.is_absolute():
            out_root = (Path(cfg["_config_dir"]) / out_root).resolve()
        suffix = "_smoke" if smoke else ""
        self.stage_a_dir = out_root / (cfg["study_name"] + suffix)
        self.study_name = cfg["study_name"] + ("_stageB" if stage == "B" else "") + suffix
        self.study_dir = out_root / self.study_name
        self.study_dir.mkdir(parents=True, exist_ok=True)

        if cfg.get("source_dir"):
            src = Path(cfg["source_dir"])
            if not src.is_absolute():
                src = (Path(cfg["_config_dir"]) / src).resolve()
            proj = pipe.build_project_from_folder(src)
        else:
            src = Path(cfg["source_project"])
            if not src.is_absolute():
                src = (Path(cfg["_config_dir"]) / src).resolve()
            proj = pipe.load_source_project(src)
        sub_cfg = cfg.get("smoke", {}) if smoke else cfg
        proj = pipe.subset_subjects(proj, sub_cfg.get("n_subjects"), cfg.get("subject_names"))
        self.source_proj = proj
        self.landmark_names = [lm["name"] for lm in proj.get("landmarks", [])]
        self.csv_path = self.study_dir / "trials.csv"
        self.timeouts = cfg.get("timeouts_s", {"groom": 3600, "optimize": 7200})
        self.weights = cfg["objective_weights"]
        self.n_modes = sub_cfg.get("eval_modes", cfg.get("eval_modes", 5))
        self.eig_file = self.study_dir / "reference_eigenvalues.json"
        rc = cfg.get("reconstruction", {})
        self.recon = recon_eval.settings(rc, Path(cfg["_config_dir"])) if rc.get("enabled") else None
        if self.recon:
            recon_eval.wp5(self.recon["code_dir"])  # fail early if the WP5 code is missing

        print(f"ShapeWorks exe : {self.exe}")
        print(f"Source         : {src}")
        print(f"Subjects       : {len(proj['data'])}")
        print(f"Landmarks      : {self.landmark_names}")
        print(f"Stage          : {stage}")
        print(f"Output         : {self.study_dir}")
        print(f"Reconstruction : {'LOO, lambda ' + str(self.recon['primary_lambda']) if self.recon else 'off'}")
        print(f"Score weights  : { {k: v for k, v in self.weights.items() if v} }")
        print(f"Search backend : {'optuna (TPE)' if HAVE_OPTUNA else 'random search (pip install optuna for TPE)'}")

    # ------------------------------------------------------------------ helpers
    def smoke_overrides(self) -> dict:
        return dict(self.cfg.get("smoke", {}).get("optimize_overrides", {})) if self.smoke else {}

    def evaluate(self, proj_file: Path, out_dir: Path, use_landmarks: bool = False) -> dict:
        """Model metrics (+ LOO reconstruction errors if enabled) of one optimized project."""
        results = pipe.read_result_files(proj_file)
        metrics = ssm_metrics.evaluate(
            results, out_dir / "eval", self.n_modes, self.landmark_names,
            use_landmarks_in_opt=use_landmarks, lm_k=self.cfg.get("landmark_transfer_k", 4),
            compute_sw_metrics=self.cfg.get("compute_shapeworks_metrics", True))
        if self.recon:
            metrics.update(recon_eval.evaluate_reconstruction(proj_file, out_dir / "recon", **self.recon))
        if self.cfg.get("diagnostics", {}).get("enabled", True) and "diagnostics" in self.cfg:
            import diagnostics
            d = {k: v for k, v in self.cfg["diagnostics"].items() if k != "enabled"}
            res = diagnostics.diagnose(proj_file, out_dir / "diag", self.landmark_names,
                                       self.recon["code_dir"] if self.recon else None, **d)
            metrics.update({k: v for k, v in res.items() if not isinstance(v, list)})
        return metrics

    def groom(self, groom_p: dict) -> Path:
        return pipe.run_groom(self.source_proj, groom_p, self.study_dir / "groom_cache",
                              self.exe, self.timeouts["groom"])

    def reference_eigenvalue(self, n_particles: int, groom_p: dict) -> float:
        """Largest covariance eigenvalue at this particle count, from a pilot run (cached)."""
        with pipe.file_lock(self.eig_file.with_suffix(".lock")):  # parallel jobs: one pilot only
            return self._reference_eigenvalue(n_particles, groom_p)

    def _reference_eigenvalue(self, n_particles: int, groom_p: dict) -> float:
        cache = json.loads(self.eig_file.read_text()) if self.eig_file.exists() else {}
        key = str(n_particles)
        if key in cache:
            return cache[key]["largest_eigenvalue"]
        pilot = dict(self.cfg["pilot_params"])
        pilot.update(self.smoke_overrides())
        pilot["number_of_particles"] = n_particles
        pdir = self.study_dir / "pilots" / f"P{n_particles}"
        print(f"\n=== pilot run at {n_particles} particles (ShapeWorks defaults) to measure the "
              f"largest covariance eigenvalue ===")
        proj_file, opt_time = pipe.run_optimize(self.groom(groom_p), pilot, pdir, self.exe,
                                                self.timeouts["optimize"])
        lam = largest_eigenvalue(pipe.read_result_files(proj_file))
        metrics = self.evaluate(proj_file, pdir)
        metrics["score"] = score_from_metrics(metrics, self.weights)
        cache[key] = {"largest_eigenvalue": lam, "pilot_params": pilot,
                      "optimize_time_s": round(opt_time, 1), "pilot_metrics": metrics}
        self.eig_file.write_text(json.dumps(cache, indent=2))
        print(f"  largest eigenvalue = {lam:.1f} mm^2  (5 % = {0.05 * lam:.1f}); "
              f"pilot score={metrics['score']:.4f}")
        return lam

    def to_shapeworks(self, opt_p: dict, groom_p: dict) -> tuple[dict, dict]:
        """Convert pseudo parameters; returns (ShapeWorks optimize params, derived values for the log)."""
        sw_opt = {k: v for k, v in opt_p.items() if k not in PSEUDO_PARAMS}
        derived: dict = {}
        if "starting_regularization_frac" in opt_p:
            lam = self.reference_eigenvalue(int(opt_p["number_of_particles"]), groom_p)
            start = opt_p["starting_regularization_frac"] * lam
            end = start / opt_p.get("regularization_ratio", 10.0)
            sw_opt["starting_regularization"] = start
            sw_opt["ending_regularization"] = end
            derived = {"reference_eigenvalue": lam, "optimize.starting_regularization": start,
                       "optimize.ending_regularization": end}
        return sw_opt, derived

    # ------------------------------------------------------------------ one trial
    def run_one(self, key, groom_p: dict, opt_p: dict, trial=None, extra: dict | None = None) -> float:
        t0 = time.time()
        dir_name = f"{key:04d}" if isinstance(key, int) else str(key)
        trial_dir = self.study_dir / "trials" / dir_name
        row = {"trial": key, "status": "ok", "score": None, "trial_dir": str(trial_dir)}
        row.update(extra or {})
        metrics: dict = {}
        derived: dict = {}
        try:
            print(f"\n=== trial {key} ===")
            print("  optimize:", opt_p)
            g_proj = self.groom(groom_p)
            sw_opt, derived = self.to_shapeworks(opt_p, groom_p)
            if derived:
                print(f"  regularization: start={derived['optimize.starting_regularization']:.2f} "
                      f"end={derived['optimize.ending_regularization']:.3f} "
                      f"(largest eigenvalue {derived['reference_eigenvalue']:.1f})")
            proj_file, opt_time = pipe.run_optimize(g_proj, sw_opt, trial_dir, self.exe,
                                                    self.timeouts["optimize"])
            use_lm = str(opt_p.get("use_landmarks", "false")).lower() in ("true", "1")
            metrics = self.evaluate(proj_file, trial_dir, use_lm)
            metrics["optimize_time_s"] = round(opt_time, 1)
            score = score_from_metrics(metrics, self.weights)
        except Exception as e:  # noqa: BLE001 - a failed trial must not stop the search
            row["status"] = f"failed: {e}"
            score = FAILED_SCORE
            trial_dir.mkdir(parents=True, exist_ok=True)
            (trial_dir / "error.txt").write_text(traceback.format_exc())
            print("  FAILED:", e)

        row["score"] = score
        row["total_time_s"] = round(time.time() - t0, 1)
        row.update({f"groom.{k}": v for k, v in groom_p.items()})
        row.update({f"optimize.{k}": v for k, v in opt_p.items()})
        row.update(derived)
        row.update(metrics)
        if trial is not None:
            for k, v in metrics.items():
                trial.set_user_attr(k, v)
        trial_dir.mkdir(parents=True, exist_ok=True)
        with open(trial_dir / "result.json", "w") as f:
            json.dump(row, f, indent=2)
        self._append_csv(row)
        summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()
                   if not k.startswith(("lm_", "diag_", "recon_surf_mean_lam"))}
        print(f"  score={score:.4f}  {summary}")
        return score

    def __call__(self, trial) -> float:
        """Optuna objective (stage A)."""
        groom_p = sample_section(trial, "groom", self.cfg["search_space"].get("groom", {}))
        opt_p = sample_section(trial, "optimize", self.cfg["search_space"].get("optimize", {}))
        opt_p.update(self.smoke_overrides())
        return self.run_one(trial.number, groom_p, opt_p, trial=trial)

    # ------------------------------------------------------------------ stage B
    def run_stage_b(self, top_n: int, particle_counts: list[int], rank_from: int | None = None,
                    part: tuple[int, int] = (0, 1)) -> None:
        """Re-run the best stage-A parameter sets at more particles.
        rank_from: rank by the stage-B results at that particle count instead of by stage A
        (cascade 128 -> 256 -> 512 -> 1024). part (i, n): this process runs every n-th of the top
        sets, starting at i, so several processes can share one level."""
        a_csv = self.stage_a_dir / "trials.csv"
        if not a_csv.exists():
            raise FileNotFoundError(f"Stage A results not found: {a_csv}")
        with open(a_csv, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
        if rank_from is None:
            rows.sort(key=lambda r: float(r["score"]))
            top = rows[:top_n]
            src = "stage-A"
        else:
            with open(self.csv_path, newline="") as f:
                prev = [r for r in csv.DictReader(f)
                        if r["status"] == "ok" and str(r.get("particles")) == str(rank_from)]
            if not prev:
                raise RuntimeError(f"no finished stage-B trials at {rank_from} particles in {self.csv_path}")
            prev.sort(key=lambda r: float(r["score"]))
            by_trial = {str(r["trial"]): r for r in rows}
            top = [by_trial[str(int(r["stage_a_trial"]))] for r in prev[:top_n]]
            src = f"P{rank_from}"
        top = top[part[0]::part[1]]
        print(f"Stage B: re-running {len(top)} of the {top_n} best {src} trials "
              f"{[r['trial'] for r in top]} at {particle_counts} particles (part {part[0] + 1}/{part[1]})")
        done = set()
        if self.csv_path.exists():
            with open(self.csv_path, newline="") as f:
                done = {r["trial"] for r in csv.DictReader(f) if r["status"] == "ok"}
        for r in top:
            groom_p = {k[6:]: parse_value(v) for k, v in r.items() if k.startswith("groom.") and v != ""}
            opt_p = {k[9:]: parse_value(v) for k, v in r.items() if k.startswith("optimize.") and v != ""}
            # absolute values are re-derived from the fractions for the new particle count
            if "starting_regularization_frac" in opt_p:
                opt_p.pop("starting_regularization", None)
                opt_p.pop("ending_regularization", None)
            opt_p.update(self.smoke_overrides())
            for n_p in particle_counts:
                key = f"A{int(r['trial']):04d}_P{n_p}"
                if key in done:
                    print(f"  {key} already done, skipped")
                    continue
                p = dict(opt_p, number_of_particles=n_p)
                if p.get("multiscale") is True:
                    p["multiscale_particles"] = min(int(p.get("multiscale_particles", 32)), n_p // 2)
                self.run_one(key, groom_p, p, extra={"stage_a_trial": int(r["trial"]),
                                                     "stage_a_score": float(r["score"]),
                                                     "particles": n_p})

    # ------------------------------------------------------------------ bookkeeping
    def _append_csv(self, row: dict) -> None:
        with pipe.file_lock(self.csv_path.with_suffix(".lock")):
            self._append_csv_locked(row)

    def _append_csv_locked(self, row: dict) -> None:
        rows = []
        if self.csv_path.exists():
            with open(self.csv_path, newline="") as f:
                rows = list(csv.DictReader(f))
        rows = [r for r in rows if str(r.get("trial")) != str(row["trial"])] + [row]
        cols: list[str] = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with open(self.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    def write_best(self) -> dict | None:
        if not self.csv_path.exists():
            return None
        with open(self.csv_path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
        if not rows:
            return None
        best = min(rows, key=lambda r: float(r["score"]))
        best["project_file"] = str(pipe.project_file(Path(best["trial_dir"])))
        with open(self.study_dir / "best_trial.json", "w") as f:
            json.dump(best, f, indent=2)
        return best


# --------------------------------------------------------------------------- main
def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (released automatically when it exits)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["_config_dir"] = str(path.resolve().parent)
    return cfg


def run_stage_a(runner: Runner, cfg: dict, args) -> None:
    n_trials = args.n_trials if args.n_trials is not None else (
        cfg.get("smoke", {}).get("n_trials", 2) if args.smoke else cfg.get("n_trials", 50))
    seed = cfg.get("seed", 42) + 1000 * args.worker      # parallel workers must not draw the same trials
    if HAVE_OPTUNA:
        url = f"sqlite:///{(runner.study_dir / 'study.db').as_posix()}"
        # heartbeat: a trial left "RUNNING" by a killed process is marked failed after the grace period
        # (also safe with several worker processes on the same study)
        # n_startup_trials: purely random trials (counted over all workers) before TPE takes over;
        # constant_liar: parallel workers do not all propose the same point
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=cfg.get("n_startup_trials", 10),
                                             constant_liar=True)
        # Workers started together race to create the database tables and the study: worker 0 goes
        # first (and enqueues the baseline), the others wait, and every worker retries on a clash.
        time.sleep(20 * args.worker)
        for attempt in range(1, 21):
            try:
                storage = optuna.storages.RDBStorage(url, heartbeat_interval=60, grace_period=300,
                                                     engine_kwargs={"connect_args": {"timeout": 120}})
                study = optuna.create_study(study_name=runner.study_name, storage=storage, sampler=sampler,
                                            direction="minimize", load_if_exists=True)
                break
            except Exception as e:  # noqa: BLE001 - e.g. "table already exists", "database is locked"
                if attempt == 20:
                    raise
                wait = random.uniform(5, 15)
                print(f"opening the Optuna study failed ({type(e).__name__}: {e}); retry {attempt} in {wait:.0f} s",
                      flush=True)
                time.sleep(wait)
        if args.worker == 0 and not args.no_baseline and len(study.trials) == 0 and cfg.get("baseline_params"):
            study.enqueue_trial(cfg["baseline_params"], skip_if_exists=True)
        timeout = args.timeout_hours * 3600 if args.timeout_hours else None
        study.optimize(runner, n_trials=n_trials, timeout=timeout)
    elif args.worker:
        raise SystemExit("parallel stage-A workers need Optuna (pip install optuna)")
    else:
        done = 0
        if runner.csv_path.exists():
            with open(runner.csv_path, newline="") as f:
                done = len(list(csv.DictReader(f)))
        for n in range(done, done + n_trials):
            t = RandomTrial(n, seed)
            if n == 0 and not args.no_baseline and cfg.get("baseline_params"):
                t = BaselineTrial(n, seed, cfg["baseline_params"])
            runner(t)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--stage", choices=["A", "B"], default="A")
    ap.add_argument("--smoke", action="store_true", help="tiny fast run to test the whole pipeline")
    ap.add_argument("--n-trials", type=int, default=None, help="stage A: number of trials")
    ap.add_argument("--no-baseline", action="store_true",
                    help="stage A: do not enqueue baseline_params as trial 0")
    ap.add_argument("--timeout-hours", type=float, default=None,
                    help="stage A: stop starting new trials after this many hours")
    ap.add_argument("--top", type=int, default=None, help="stage B: number of stage-A trials to re-run")
    ap.add_argument("--particles", type=int, nargs="+", default=None, help="stage B: particle counts")
    ap.add_argument("--worker", type=int, default=0,
                    help="stage A: index of this process when several share one study (different seeds)")
    ap.add_argument("--rank-from", type=int, default=None,
                    help="stage B: rank by the stage-B results at this particle count (cascade)")
    ap.add_argument("--part", default="1/1", help="stage B: i/n = run every n-th top set starting at the i-th")
    ap.add_argument("--done-file", type=Path, default=None,
                    help="write {\"status\": \"ok\"} here when finished (used by batch.py)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    keep_awake()
    runner = Runner(cfg, args.smoke, args.stage)

    if args.stage == "A":
        run_stage_a(runner, cfg, args)
    else:
        sb = dict(cfg.get("stage_b", {}))
        if args.smoke:
            sb.update(cfg.get("smoke", {}).get("stage_b", {}))
        i, n = (int(x) for x in args.part.split("/"))
        runner.run_stage_b(args.top or sb.get("top_n", 5), args.particles or sb.get("particles", [512, 1024]),
                           rank_from=args.rank_from, part=(i - 1, n))

    best = runner.write_best()
    if args.done_file:
        args.done_file.parent.mkdir(parents=True, exist_ok=True)
        args.done_file.write_text(json.dumps({"status": "ok" if best else "failed",
                                              "finished": time.strftime("%Y-%m-%d %H:%M")}))
    print("\n================ done ================")
    print(f"Trials table : {runner.csv_path}")
    if best:
        print(f"Best trial   : {best['trial']}  score={float(best['score']):.4f}")
        print(f"Best project : {best['project_file']}  (open in ShapeWorks Studio)")
    else:
        print("No successful trial.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
