"""
Round 4 of the manual tuning, for both bones at once. Run this file from PyCharm (Run 'round4').

Per bone, one after the other:
  1. the base (round 3 winner), re-run on this machine so the comparison is like for like
       femur f03_rw_5 = defaults + relative_weighting 5
       tibia t03_rw_5 = defaults + iterations_per_split 3000 + relative_weighting 5
  2. three variants of that base, one change each:
       optimization_iterations 3000, multiscale on, initial_relative_weighting 0.01
The two bones run in parallel. Variants that already exist are skipped, so re-running after an
interruption continues where it stopped (delete a half-finished trials/<name> folder first).

Output: runs/<bone>_round4.log (full log), runs/<bone>_R_manual/tuning_log.md (comparison tables),
runs/<bone>_R_manual/trials/<name>/ (<name>.swproj for Studio, diag/*.png).
Closing PyCharm (or pressing Stop) stops the run.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

BASE_SETTINGS = {
    "femur": ["relative_weighting=5"],
    "tibia": ["iterations_per_split=3000", "relative_weighting=5"],
}
VARIANTS = [  # (name suffix, --set values, note)
    ("05_optit3000", ["optimization_iterations=3000"],
     "Modes jittery at 1000 optimization iterations: check convergence"),
    ("05_multiscale", ["multiscale=true", "multiscale_particles=32"],
     "Uneven distribution, unstable correspondence: coarse-to-fine initialization"),
    ("05_irw0.01", ["initial_relative_weighting=0.01"],
     "Uneven distribution: weaker correspondence during initialization"),
]


def jobs_for(bone: str) -> list[list[str]]:
    p = bone[0]                     # 'f' or 't'
    base = f"{p}03_rw_5"
    cfg = f"configs/{bone}.json"
    jobs = [["--config", cfg, "--name", base, "--base", "defaults", "--set", *BASE_SETTINGS[bone],
             "--note", "base for round 4, re-run on this machine"]]
    for suffix, sets, note in VARIANTS:
        jobs.append(["--config", cfg, "--name", p + suffix, "--base", base, "--set", *sets, "--note", note])
    return jobs


def run_bone(bone: str, failures: list) -> None:
    log = HERE / "runs" / f"{bone}_round4.log"
    for args in jobs_for(bone):
        name = args[args.index("--name") + 1]
        done = HERE / "runs" / f"{bone}_R_manual" / "trials" / name / "result.json"
        if done.exists():
            print(f"[{bone}] {name}: already done, skipped", flush=True)
            continue
        print(f"[{bone}] {name}: started {time.strftime('%H:%M')}", flush=True)
        t0 = time.time()
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n===== {name} {time.strftime('%Y-%m-%d %H:%M')} =====\n")
            f.flush()
            rc = subprocess.run([sys.executable, "-u", "run_variant.py", *args], cwd=HERE,
                                stdout=f, stderr=subprocess.STDOUT).returncode
        ok = rc == 0 and done.exists() and '"status": "ok"' in done.read_text()
        print(f"[{bone}] {name}: {'ok' if ok else 'FAILED - see ' + str(log)} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        if not ok:
            failures.append(f"{bone}/{name}")


def main() -> int:
    (HERE / "runs").mkdir(exist_ok=True)
    print(f"Python: {sys.executable}")
    print("Logs: runs/femur_round4.log, runs/tibia_round4.log\n", flush=True)
    failures: list = []
    threads = [threading.Thread(target=run_bone, args=(b, failures)) for b in ("femur", "tibia")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for bone in ("femur", "tibia"):
        print(f"\n==================== {bone} ====================", flush=True)
        subprocess.run([sys.executable, "run_variant.py", "--config", f"configs/{bone}.json", "--summary"],
                       cwd=HERE)
    print("\nFailed: " + (", ".join(failures) if failures else "none"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
