"""
ShapeWorks pipeline helpers: build per-trial projects, run groom (cached) and optimize.

Groom and optimize are run through the `shapeworks.exe` CLI in a subprocess, so a crash,
hang or memory blow-up in one trial cannot kill the whole search (a timeout is enforced).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

DEFAULT_SW_EXE_CANDIDATES = [
    r"C:\Program Files\ShapeWorks\bin\shapeworks.exe",
    r"C:\Program Files (x86)\ShapeWorks\bin\shapeworks.exe",
]


def find_shapeworks_exe(configured: str | None = None) -> str:
    if configured and Path(configured).is_file():
        return configured
    found = shutil.which("shapeworks")
    if found:
        return found
    for cand in DEFAULT_SW_EXE_CANDIDATES:
        if Path(cand).is_file():
            return cand
    raise FileNotFoundError(
        "Could not find shapeworks.exe. Set 'shapeworks_exe' in the config file."
    )


class _FallbackLock:
    """Inter-process lock on a file (used when the 'filelock' package is missing)."""

    def __init__(self, path):
        self.path = str(path)
        self.fh = None

    def __enter__(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+")
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    self.fh.seek(0)
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(1)
        else:
            import fcntl
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        try:
            if os.name == "nt":
                import msvcrt
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        finally:
            self.fh.close()


def file_lock(path):
    """Context manager: exclusive lock between processes (parallel batch jobs on the same study).
    The OS releases it when a process dies, so a killed run never leaves a stale lock."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        from filelock import FileLock
        return FileLock(str(path))
    except ImportError:
        return _FallbackLock(path)


def sw_str(value) -> str:
    """ShapeWorks project files store every parameter as a string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def load_source_project(path: str | Path) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        proj = json.load(f)
    base = path.parent
    # Resolve every subject file to an absolute path so the project can be moved anywhere.
    for row in proj["data"]:
        for key, val in list(row.items()):
            if key.startswith(("shape_", "landmarks_file_")) and val:
                row[key] = str((base / val.replace("\\", "/")).resolve())
        # Remove results of previous runs, they will be regenerated.
        for key in list(row.keys()):
            if key.startswith(("groomed_", "local_particles_", "world_particles_",
                               "alignment_", "procrustes_")):
                del row[key]
    return proj


def read_landmark_names(path: Path) -> list[tuple[str, str]]:
    """Parse lines like 'GT: Greater trochanter' -> [('GT', 'Greater trochanter'), ...]."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if ":" in line:
            name, desc = line.split(":", 1)
            out.append((name.strip(), desc.strip()))
    return out


def build_project_from_folder(data_dir: str | Path, landmark_suffix: str = "_landmarks.particles",
                              names_file: str = "landmark_names.txt") -> dict:
    """Build an in-memory ShapeWorks project from a folder of <name>.stl + <name>_landmarks.particles."""
    data_dir = Path(data_dir).resolve()
    rows, skipped = [], []
    for stl in sorted(data_dir.glob("*.stl")):
        lm = data_dir / f"{stl.stem}{landmark_suffix}"
        if not lm.exists():
            skipped.append(stl.name)
            continue
        rows.append({"name": stl.stem, "shape_1": str(stl), "landmarks_file_1": str(lm)})
    if skipped:
        print(f"WARNING: no landmark file for {skipped}, these subjects are skipped")
    if not rows:
        raise FileNotFoundError(f"No .stl + landmark pairs found in {data_dir}")

    lm_defs = []
    nf = data_dir / names_file
    if nf.exists():
        palette = ["#ffaf4e", "#74ff7a", "#8fd6ff", "#ff0000", "#ffe900", "#6c00d4",
                   "#0000ff", "#ff5e7a", "#00c8a0", "#a0522d", "#808080", "#ff00ff"]
        for i, (name, desc) in enumerate(read_landmark_names(nf)):
            lm_defs.append({"domain": "1", "name": name, "visible": "true",
                            "color": palette[i % len(palette)], "comment": desc})
    return {
        "data": rows,
        "groom": {"1": {}},
        "optimize": {},
        "landmarks": lm_defs,
        "project": {"version": "2"},
    }


def subset_subjects(proj: dict, n_subjects: int | None, names: list[str] | None = None) -> dict:
    proj = copy.deepcopy(proj)
    if names:
        keep = set(names)
        proj["data"] = [r for r in proj["data"] if r["name"] in keep]
    if n_subjects:
        proj["data"] = sorted(proj["data"], key=lambda r: r["name"])[:n_subjects]
    return proj


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:10]


def _run_cli(exe: str, verb: str, project_file: Path, log_file: Path, timeout_s: float) -> float:
    t0 = time.time()
    with open(log_file, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(
            [exe, verb, "--name", project_file.name],
            cwd=project_file.parent,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
        )
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"shapeworks {verb} failed (exit {proc.returncode}), see {log_file}")
    text = log_file.read_text(encoding="utf-8", errors="replace")
    if "[error]" in text:
        first = next(l for l in text.splitlines() if "[error]" in l)
        raise RuntimeError(f"shapeworks {verb} reported an error: {first.strip()} (log: {log_file})")
    return dt


def _rel(target: str | Path, start: Path) -> str:
    return os.path.relpath(Path(target), start).replace("\\", "/")


def run_groom(source_proj: dict, groom_params: dict, cache_root: Path, exe: str,
              timeout_s: float) -> Path:
    """Groom once per unique (subjects, groom params) combination and cache the result.

    Returns the path of the groomed project file.
    """
    key = _hash({"subjects": [r["name"] for r in source_proj["data"]], "groom": groom_params})
    with file_lock(cache_root / f"groom_{key}.lock"):  # parallel jobs: groom once, others wait
        return _run_groom_locked(source_proj, groom_params, cache_root / f"groom_{key}", exe, timeout_s)


def _run_groom_locked(source_proj: dict, groom_params: dict, gdir: Path, exe: str, timeout_s: float) -> Path:
    proj_file = gdir / "groom.swproj"
    done_flag = gdir / "DONE"
    if done_flag.exists():
        return proj_file

    if gdir.exists():
        shutil.rmtree(gdir)
    (gdir / "landmarks").mkdir(parents=True)

    proj = copy.deepcopy(source_proj)
    for row in proj["data"]:
        for key_, val in list(row.items()):
            if key_.startswith("landmarks_file_") and val:
                # Local copy: ShapeWorks rewrites paths as relative ones, which is fragile for
                # files that live far away (e.g. on 8.3 short paths). Local copies are robust.
                dst = gdir / "landmarks" / Path(val).name
                shutil.copy2(val, dst)
                row[key_] = _rel(dst, gdir)
            elif key_.startswith("shape_") and val:
                row[key_] = _rel(val, gdir)

    domain_groom = proj["groom"].setdefault("1", {})
    for k, v in groom_params.items():
        domain_groom[k] = sw_str(v)

    with open(proj_file, "w", encoding="utf-8") as f:
        json.dump(proj, f, indent=4)

    _run_cli(exe, "groom", proj_file, gdir / "groom.log", timeout_s)
    with open(gdir / "groom_params.json", "w") as f:
        json.dump(groom_params, f, indent=2)
    done_flag.write_text("ok")
    return proj_file


def project_file(trial_dir: Path) -> Path:
    """The project file of a trial folder: <folder name>.swproj (older runs: trial.swproj)."""
    trial_dir = Path(trial_dir)
    for c in (trial_dir / f"{trial_dir.name}.swproj", trial_dir / "trial.swproj"):
        if c.exists():
            return c
    found = sorted(trial_dir.glob("*.swproj"))
    return found[0] if len(found) == 1 else trial_dir / f"{trial_dir.name}.swproj"


def run_optimize(groomed_proj_file: Path, opt_params: dict, trial_dir: Path, exe: str,
                 timeout_s: float, name: str | None = None) -> tuple[Path, float]:
    """Create a trial project from a groomed project, set optimize params and run optimize.
    The project file is named <name or folder name>.swproj so projects are distinguishable in Studio."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    gdir = groomed_proj_file.parent
    with open(groomed_proj_file, "r", encoding="utf-8") as f:
        proj = json.load(f)

    for row in proj["data"]:
        for key, val in list(row.items()):
            if key.startswith(("shape_", "landmarks_file_", "groomed_")) and val:
                abs_path = (gdir / val.replace("\\", "/")).resolve()
                row[key] = _rel(abs_path, trial_dir)
            elif key.startswith(("local_particles_", "world_particles_", "procrustes_")):
                del row[key]

    for k, v in opt_params.items():
        proj["optimize"][k] = sw_str(v)
    proj["optimize"]["optimize_output_prefix"] = "<project>_particles"

    proj_file = trial_dir / f"{name or trial_dir.name}.swproj"
    with open(proj_file, "w", encoding="utf-8") as f:
        json.dump(proj, f, indent=4)

    runtime = _run_cli(exe, "optimize", proj_file, trial_dir / "optimize.log", timeout_s)
    return proj_file, runtime


def read_result_files(proj_file: Path) -> list[dict]:
    """Return, per subject: name, local particle file, world particle file, landmark file."""
    with open(proj_file, "r", encoding="utf-8") as f:
        proj = json.load(f)
    base = proj_file.parent
    out = []
    for row in proj["data"]:
        def p(key):
            v = row.get(key)
            return (base / v.replace("\\", "/")).resolve() if v else None
        out.append({
            "name": row["name"],
            "local": p("local_particles_1"),
            "world": p("world_particles_1"),
            "landmarks": p("landmarks_file_1"),
        })
    missing = [r["name"] for r in out if r["local"] is None or not r["local"].exists()]
    if missing:
        raise RuntimeError(f"Optimize produced no particles for: {missing[:5]}")
    return out
