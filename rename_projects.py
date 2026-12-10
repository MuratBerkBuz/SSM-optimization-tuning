"""
Rename old project files `trial.swproj` to `<folder name>.swproj`, so projects opened in ShapeWorks
Studio can be told apart (new runs are already named like this). k-fold models
(`<label>/fold<i>/trial.swproj`) become `<label>_fold<i>.swproj`.

Only the project file is renamed; the paths inside it (e.g. `trial_particles/...`) stay valid, and
all scripts find both the old and the new name. Run from PyCharm (set ROOT) or:
    python rename_projects.py [folder]          default: runs/
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = "runs"          # used when no argument is given (PyCharm Run button)


def new_name(proj: Path) -> Path:
    d = proj.parent
    name = f"{d.parent.name}_{d.name}" if re.fullmatch(r"fold\d+", d.name) else d.name
    return d / f"{name}.swproj"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = (HERE / (argv[0] if argv else ROOT)).resolve()
    n = 0
    for proj in sorted(root.rglob("trial.swproj")):
        if "groom_cache" in proj.parts:
            continue
        target = new_name(proj)
        if target.exists():
            print(f"skip (exists): {target}")
            continue
        proj.rename(target)
        n += 1
        print(f"{proj.relative_to(root)}  ->  {target.name}")
    print(f"\n{n} project files renamed under {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
