"""
Batch runner for long unattended runs (e.g. overnight on the Linux PC). Run from PyCharm:
set JOB_FILE below (or pass it as the first argument) and press Run.

A job file (jobs/*.json) lists what to run; the runner expands it into tasks, runs `workers` of them
at the same time, respects dependencies (a variant whose base is produced in the same batch waits
for it), skips tasks that are already finished (so an interrupted batch continues where it stopped)
and writes summaries at the end.

Job types (bone = "femur" or "tibia"; configs/<bone>.json is used):
  {"type": "variant",   "bone": "femur", "name": "f03_rw_5", "base": "defaults",
   "set": {"relative_weighting": 5}, "note": "why"}
  {"type": "grid",      "bone": "femur", "name": "f06_rw", "base": "f03_rw_5",
   "grid": {"relative_weighting": [2, 5, 10]}, "set": {}, "note": "..."}      -> f06_rw_2, f06_rw_5, ...
  {"type": "factorial", "bone": "femur", "prefix": "f07", "base": "f03_rw_5",
   "factors": {"relative_weighting": [2, 5], "multiscale": [false, true]}, "note": "..."}
                                                                   -> f07_rw2_ms0, f07_rw2_ms1, ...
   A key "a+b" sets both parameters to the same value, e.g.
   "iterations_per_split+optimization_iterations": [6000, 8000]    -> ..._it6000_..., ..._it8000_...
  {"type": "kfold",     "bone": "femur", "candidates": ["defaults", "f03_rw_5"], "particles": 512,
   "k": 5, "seed": 0}                                              -> one task per candidate
  {"type": "external",  "bone": "tibia", "models": ["t01_defaults", "t03_rw_5"]}
  {"type": "learning",  "bone": "tibia", "candidate": "t10_rw8_it8000_ms0", "repeats": [0, 1, 2],
   "sizes": [5, 8, 12, 16, 20, 23], "test_size": 5, "external": true}   -> one task per repeat
  {"type": "landmarks", "bone": "femur", "kfold": "f10_rw8_it8000_ms0_P512"}
  {"type": "landmarks", "bone": "tibia", "model": "t10_rw8_it8000_ms0", "external": true}
   (a landmarks job on a k-fold label waits for that k-fold task if it is in the same batch)
  {"type": "preop",     "bone": "femur", "kfold": "f10_rw8_it8000_ms0_P512", "k": 5}
   (preoperative landmark sets: one task per fold + a summary task, see preop_landmarks.py)
  {"type": "search",    "bone": "femur", "config": "configs/femur_v6.json", "workers": 3, "hours": 6,
   "cascade": [[256, 12, 3], [512, 5, 5], [1024, 1, 1]]}
   (run_param_search.py: stage A with `workers` processes sharing one Optuna study for `hours`, then
   per cascade step [particles, top, parts] the best `top` of the previous step re-run at
   `particles`, split over `parts` processes; each step waits for the previous one.
   "skip_stage_a": true, "rank_from": 512 continues a finished search: no stage A, the first cascade
   step ranks by the existing 512-particle results; runs that already exist are skipped)
  {"type": "script",    "bone": "tibiamix", "id": "prepare", "script": "make_mixed_dataset.py", "args": []}
Any job may have "after": [task ids] (e.g. "tibiamix:script:prepare"): its tasks wait for those.
learning: optional "pool", "always" (regex) and "label"; kfold: optional "label_suffix".

Top level: {"workers": 3, "jobs": [...]}. ShapeWorks uses several cores per run, so 2-4 workers
is usually best; check the CPU load in the first minutes and adjust.

Output: runs/batches/<job file name>/  logs/<task>.log, status.json,
        variants_summary.csv (one row per variant of this batch, all metrics),
        and the usual per-study folders (runs/<bone>_R_manual, <bone>_kfold, <bone>_external).
Copy runs/<bone>_R_manual (whole folder) to the Windows PC to open trials in Studio.
"""
from __future__ import annotations

import csv
import itertools
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOB_FILE = "jobs/night7.json"         # used when no argument is given (PyCharm Run button)

ABBREV = {"relative_weighting": "rw", "initial_relative_weighting": "irw", "optimization_iterations": "oi",
          "iterations_per_split": "ips", "starting_regularization_frac": "reg", "regularization_ratio": "rr",
          "multiscale": "ms", "multiscale_particles": "msp", "number_of_particles": "np",
          "use_normals": "nrm", "normals_strength": "ns", "use_landmarks": "lm",
          "iterations_per_split+optimization_iterations": "it"}


def linked(key: str, value) -> dict:
    """A factor/grid key may join several parameters with '+' (all get the same value),
    e.g. "iterations_per_split+optimization_iterations": 8000."""
    return {k: value for k in key.split("+")}

KEY_METRICS = ["recon_surf_mean_mm", "recon_surf_p95_mm", "recon_oracle_mm", "diag_spacing_cv",
               "diag_mode1_rough_mean", "diag_mode2_rough_mean", "diag_mode3_rough_mean",
               "generalization_K_mm", "specificity_K_mm", "compactness_K", "optimize_time_s"]


def short(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    return str(v)


def sets_args(d: dict) -> list[str]:
    return [f"{k}={json.dumps(v) if isinstance(v, bool) else v}" for k, v in d.items()]


class Task:
    def __init__(self, tid, bone, argv, script, produces=None, needs=(), done_file=None, after=()):
        self.id, self.bone, self.argv, self.script = tid, bone, argv, script
        self.after = set(after)             # ids of tasks in this batch that must finish first
        self.produces = produces            # variant name this task creates (or None)
        self.needs = set(needs)             # variant names that must exist first
        self.done_file = done_file
        self.state = "pending"              # pending | running | ok | failed | skipped
        self.t0 = self.t1 = None


def manual_trial(bone: str, name: str) -> Path:
    cfg = json.loads((HERE / "configs" / f"{bone}.json").read_text(encoding="utf-8"))
    study = cfg.get("manual", {}).get("study_name", f"{bone}_R_manual")
    return (HERE / "configs" / cfg["output_dir"]).resolve() / study / "trials" / name


def expand(jobs: list[dict]) -> list[Task]:
    tasks: list[Task] = []

    def variant(bone, name, base, sets, note):
        argv = ["--config", f"configs/{bone}.json", "--name", name, "--base", base, "--note", note]
        if sets:
            argv += ["--set", *sets_args(sets)]
        tasks.append(Task(f"{bone}:{name}", bone, argv, "run_variant.py", produces=name,
                          needs=[] if base == "defaults" else [base],
                          done_file=manual_trial(bone, name) / "result.json"))

    for j in jobs:
        n_before = len(tasks)
        t, bone = j["type"], j["bone"]
        note = j.get("note", "")
        if t == "variant":
            variant(bone, j["name"], j.get("base", "defaults"), j.get("set", {}), note)
        elif t == "grid":
            (key, vals), = j["grid"].items()
            for v in vals:
                variant(bone, f"{j['name']}_{short(v)}", j.get("base", "defaults"),
                        {**j.get("set", {}), **linked(key, v)}, note)
        elif t == "factorial":
            keys = list(j["factors"])
            for combo in itertools.product(*(j["factors"][k] for k in keys)):
                name = j["prefix"] + "_" + "_".join(f"{ABBREV.get(k, k)}{short(v)}" for k, v in zip(keys, combo))
                sets = dict(j.get("set", {}))
                for k, v in zip(keys, combo):
                    sets.update(linked(k, v))
                variant(bone, name, j.get("base", "defaults"), sets, note)
        elif t == "kfold":
            for c in j["candidates"]:
                argv = ["--config", f"configs/{bone}.json", "--candidates", c, "--k", str(j.get("k", 5)),
                        "--seed", str(j.get("seed", 0))]
                if j.get("particles"):
                    argv += ["--particles", str(j["particles"])]
                if j.get("set"):
                    argv += ["--set", *sets_args(j["set"])]
                if j.get("label_suffix"):
                    argv += ["--label-suffix", j["label_suffix"]]
                tasks.append(Task(f"{bone}:kfold:{c}:P{j.get('particles', '')}{j.get('label_suffix', '')}", bone,
                                  argv, "kfold_eval.py",
                                  needs=[] if c == "defaults" or "/" in c else [c]))
        elif t == "external":
            argv = ["--config", f"configs/{bone}.json", "--models", *j["models"]]
            tasks.append(Task(f"{bone}:external", bone, argv, "external_test.py",
                              needs=[m for m in j["models"] if "/" not in m]))
        elif t == "learning":
            c = j["candidate"]
            for r in j.get("repeats", [0, 1, 2, 3]):
                argv = ["--config", f"configs/{bone}.json", "--candidate", c, "--repeats", str(r),
                        "--sizes", *map(str, j.get("sizes", [5, 8, 12, 16, 20, 23])),
                        "--test-size", str(j.get("test_size", 5))]
                if j.get("external"):
                    argv.append("--external")
                for k in ("pool", "always", "label"):
                    if j.get(k):
                        argv += [f"--{k}", j[k]]
                if j.get("set"):
                    argv += ["--set", *sets_args(j["set"])]
                tasks.append(Task(f"{bone}:learning:{j.get('label') or c}:r{r}", bone, argv, "learning_curve.py",
                                  needs=[] if c == "defaults" or "/" in c else [c]))
        elif t == "landmarks":
            argv = ["--config", f"configs/{bone}.json"]
            after = []
            if j.get("kfold"):
                argv += ["--kfold", j["kfold"]]
                cand, _, p = j["kfold"].rpartition("_P")
                after = [f"{bone}:kfold:{cand}:P{p}"]
                tid = f"{bone}:landmarks:kfold:{j['kfold']}"
            else:
                argv += ["--model", j["model"], "--external"]
                tid = f"{bone}:landmarks:external:{j['model']}"
            for k in ("reps", "max_evals", "weight_sigma"):
                if k in j:
                    argv += [f"--{k.replace('_', '-')}", str(j[k])]
            if "sigmas" in j:
                argv += ["--sigmas", *map(str, j["sigmas"])]
            tasks.append(Task(tid, bone, argv, "landmark_study.py", after=after,
                              needs=[j["model"]] if j.get("model") and "/" not in j["model"] else []))
        elif t == "preop":
            cand, _, p = j["kfold"].rpartition("_P")
            base = ["--config", f"configs/{bone}.json", "--kfold", j["kfold"]]
            for k in ("reps", "sigma_palpable", "sigma_kinematic"):
                if k in j:
                    base += [f"--{k.replace('_', '-')}", str(j[k])]
            for k in ("lambdas", "sigmas", "sigmas_extra"):
                if k in j:
                    base += [f"--{k.replace('_', '-')}", *map(str, j[k])]
            fold_ids = []
            for i in range(j.get("k", 5)):
                fold_ids.append(f"{bone}:preop:{j['kfold']}:fold{i}")
                tasks.append(Task(fold_ids[-1], bone, base + ["--fold", str(i)], "preop_landmarks.py",
                                  after=[f"{bone}:kfold:{cand}:P{p}"]))
            tasks.append(Task(f"{bone}:preop:{j['kfold']}:summary", bone, base + ["--summarize"],
                              "preop_landmarks.py", after=fold_ids))
        elif t == "search":
            cfg_rel = j.get("config", f"configs/{bone}.json")
            cfg = json.loads((HERE / cfg_rel).read_text(encoding="utf-8"))
            study = cfg["study_name"]
            sdir = (HERE / Path(cfg_rel).parent / cfg["output_dir"]).resolve() / study
            a_ids = []
            for w in range(0 if j.get("skip_stage_a") else j.get("workers", 3)):
                a_ids.append(f"{bone}:search:{study}:A:w{w}")
                tasks.append(Task(a_ids[-1], bone,
                                  ["--config", cfg_rel, "--stage", "A", "--worker", str(w),
                                   "--n-trials", str(j.get("max_trials_per_worker", 100000)),
                                   "--timeout-hours", str(j["hours"]),
                                   "--done-file", str(sdir / f"stageA_w{w}.done.json")]
                                  + (["--no-baseline"] if w else []),
                                  "run_param_search.py", done_file=sdir / f"stageA_w{w}.done.json",
                                  after=j.get("after", [])))
            # skip_stage_a: continue an earlier search; the first cascade step ranks by the earlier
            # stage-B results at "rank_from" particles (or by stage A if rank_from is not given)
            prev_ids, prev_p = a_ids or list(j.get("after", [])), j.get("rank_from")
            bdir = sdir.parent / f"{study}_stageB"
            for p, top, parts in j.get("cascade", []):
                ids = []
                for i in range(1, parts + 1):
                    ids.append(f"{bone}:search:{study}:B{p}:part{i}of{parts}")
                    done = bdir / f"P{p}_part{i}of{parts}.done.json"
                    tasks.append(Task(ids[-1], bone,
                                      ["--config", cfg_rel, "--stage", "B", "--top", str(top), "--particles", str(p),
                                       "--part", f"{i}/{parts}", "--done-file", str(done)]
                                      + (["--rank-from", str(prev_p)] if prev_p else []),
                                      "run_param_search.py", done_file=done, after=prev_ids))
                prev_ids, prev_p = ids, p
        elif t == "script":
            tasks.append(Task(f"{bone}:script:{j['id']}", bone, list(map(str, j.get("args", []))), j["script"]))
        else:
            raise SystemExit(f"unknown job type {t!r}")
        for task in tasks[n_before:]:
            task.after |= set(j.get("after", []))
    ids = [t.id for t in tasks]
    for t in tasks:
        t.after &= set(ids)                 # dependencies outside this batch must already exist
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate tasks in the job file: {sorted(dup)}")
    return tasks


def write_status(path: Path, tasks: list[Task]) -> None:
    st = [{"task": t.id, "state": t.state,
           "minutes": round(((t.t1 or time.time()) - t.t0) / 60, 1) if t.t0 else None} for t in tasks]
    path.write_text(json.dumps(st, indent=2))


def summarize(tasks: list[Task], out: Path) -> None:
    rows = []
    for t in tasks:
        if t.produces and t.done_file and t.done_file.exists():
            r = json.loads(t.done_file.read_text())
            rows.append({"bone": t.bone, "name": t.produces, "base": r.get("base"), "changes": r.get("changes"),
                         "status": r.get("status"), **{k: r.get(k) for k in r
                                                       if k.startswith(("recon_", "diag_")) or k in KEY_METRICS}})
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "variants_summary.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            wr.writerows(rows)
        for bone in sorted({r["bone"] for r in rows}):
            ok = [r for r in rows if r["bone"] == bone and r["status"] == "ok"]
            if not ok:
                continue
            rough = lambda r: sum(float(r.get(f"diag_mode{m}_rough_mean") or 9) for m in (1, 2, 3)) / 3
            print(f"\n--- {bone}: {len(ok)} variants ---")
            print("  smoothest modes (mean roughness of modes 1-3):")
            for r in sorted(ok, key=rough)[:6]:
                print(f"    {r['name']:32s} {rough(r):.3f}   recon LOO {float(r['recon_surf_mean_mm']):.3f} mm"
                      f"   spacing CV {float(r['diag_spacing_cv']):.3f}")
            print("  lowest LOO reconstruction error:")
            for r in sorted(ok, key=lambda r: float(r["recon_surf_mean_mm"]))[:6]:
                print(f"    {r['name']:32s} {float(r['recon_surf_mean_mm']):.3f} mm   roughness {rough(r):.3f}")
        print(f"\nall variants: {out / 'variants_summary.csv'}")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    job_file = (HERE / (argv[0] if argv else JOB_FILE)).resolve()
    spec = json.loads(job_file.read_text(encoding="utf-8"))
    tasks = expand(spec["jobs"])
    workers = int(spec.get("workers", 2))
    out = HERE / "runs" / "batches" / job_file.stem
    (out / "logs").mkdir(parents=True, exist_ok=True)
    producers = {(t.bone, t.produces): t for t in tasks if t.produces}
    by_id = {t.id: t for t in tasks}

    for t in tasks:
        if t.done_file is not None and t.done_file.exists() and '"status": "ok"' in t.done_file.read_text():
            t.state = "ok"                  # a failed variant is run again
    print(f"batch {job_file.name}: {len(tasks)} tasks ({sum(t.state == 'ok' for t in tasks)} already done), "
          f"{workers} at a time. Logs: {out / 'logs'}\nPython: {sys.executable}\n", flush=True)

    lock = threading.Lock()

    def ready(t: Task) -> str:
        """'yes', 'wait' or 'blocked' (a dependency failed / is missing)."""
        for a in t.after:
            st = by_id[a].state
            if st in ("failed", "skipped"):
                return "blocked"
            if st != "ok":
                return "wait"
        for n in t.needs:
            p = producers.get((t.bone, n))
            if p is None:
                if not manual_trial(t.bone, n).joinpath("result.json").exists():
                    return "blocked"
            elif p.state in ("failed", "skipped"):
                return "blocked"
            elif p.state != "ok":
                return "wait"
        return "yes"

    def run(t: Task) -> None:
        log = out / "logs" / (t.id.replace(":", "__").replace("/", "_") + ".log")
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} {t.script} {' '.join(t.argv)}\n")
            f.flush()
            rc = subprocess.run([sys.executable, "-u", t.script, *t.argv], cwd=HERE,
                                stdout=f, stderr=subprocess.STDOUT).returncode
        ok = rc == 0 and (t.done_file is None or (t.done_file.exists()
                                                  and '"status": "ok"' in t.done_file.read_text()))
        with lock:
            t.t1 = time.time()
            t.state = "ok" if ok else "failed"
            n_done = sum(x.state in ("ok", "failed", "skipped") for x in tasks)
            print(f"{time.strftime('%H:%M')}  {'ok    ' if ok else 'FAILED'} {t.id:45s} "
                  f"{(t.t1 - t.t0) / 60:6.1f} min   [{n_done}/{len(tasks)}]"
                  + ("" if ok else f"   log: {log}"), flush=True)

    running: list[threading.Thread] = []
    t_start = time.time()
    while True:
        with lock:
            running = [th for th in running if th.is_alive()]
            pending = [t for t in tasks if t.state == "pending"]
            for t in pending:
                if ready(t) == "blocked":
                    t.state = "skipped"
                    print(f"{time.strftime('%H:%M')}  SKIP   {t.id:45s} (its base/candidate failed or is missing)",
                          flush=True)
            pending = [t for t in tasks if t.state == "pending"]
            if not pending and not running:
                break
            for t in pending:
                if len(running) >= workers:
                    break
                if ready(t) == "yes":
                    t.state, t.t0 = "running", time.time()
                    print(f"{time.strftime('%H:%M')}  start  {t.id}", flush=True)
                    th = threading.Thread(target=run, args=(t,), daemon=True)
                    th.start()
                    running.append(th)
            write_status(out / "status.json", tasks)
        time.sleep(5)
    write_status(out / "status.json", tasks)

    print(f"\nbatch finished in {(time.time() - t_start) / 3600:.1f} h: "
          f"{sum(t.state == 'ok' for t in tasks)} ok, {sum(t.state == 'failed' for t in tasks)} failed, "
          f"{sum(t.state == 'skipped' for t in tasks)} skipped")
    summarize(tasks, out)
    for bone in sorted({t.bone for t in tasks if t.script == "kfold_eval.py"}):
        print(f"\n--- {bone}: k-fold held-out test ---", flush=True)
        subprocess.run([sys.executable, "kfold_eval.py", "--config", f"configs/{bone}.json", "--compare"],
                       cwd=HERE)
    for bone in sorted({t.bone for t in tasks if t.script == "learning_curve.py"}):
        print(f"\n--- {bone}: learning curve ---", flush=True)
        subprocess.run([sys.executable, "learning_curve.py", "--config", f"configs/{bone}.json", "--summarize"],
                       cwd=HERE)
    for t in tasks:
        if t.script == "landmark_study.py" and t.state == "ok":
            print(f"\n--- {t.id}: see runs/{t.bone}_landmarks/*/summary.txt ---", flush=True)
        if t.script == "preop_landmarks.py" and t.id.endswith(":summary") and t.state == "ok":
            print(f"\n--- {t.id}: see runs/{t.bone}_preop/*/summary.txt ---", flush=True)
    return 0 if all(t.state == "ok" for t in tasks) else 1


if __name__ == "__main__":
    sys.exit(main())
