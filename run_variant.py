"""
Manual, diagnosis-driven tuning: run one parameter variant, compare it with its base, keep a log.

Each variant = a base (ShapeWorks defaults or an earlier variant) + a few changed parameters.
It is groomed (cached), optimized, and evaluated with
  - model metrics (compactness, generalization, specificity, landmark transfer),
  - LOO reconstruction (recon_eval.py),
  - correspondence diagnostics (diagnostics.py: spacing, mode roughness, normals, regions),
and a comparison with the base is printed and appended to <study>/tuning_log.md.

Examples (from this folder, shapeworks env):
  python run_variant.py --config configs/femur.json --name f01_defaults --base defaults \
      --note "ShapeWorks defaults, regularization 5 % of the largest eigenvalue"
  python run_variant.py --config configs/femur.json --name f02_init3000 --base f01_defaults \
      --set iterations_per_split=3000 --note "uneven spacing on the femoral head"
  python run_variant.py --config configs/femur.json --name f03_rw --base f02_init3000 \
      --grid relative_weighting=2,5,10 --note "head modes rough: more correspondence weight"
  python run_variant.py --config configs/femur.json --summary        # table of all variants

Parameters are ShapeWorks optimize names, plus
  starting_regularization_frac  start = frac x largest covariance eigenvalue (measured once per
  regularization_ratio          particle count by a pilot run), end = start / ratio.
Setting starting_regularization / ending_regularization directly overrides the fractions.
Results: runs/<bone>_R_manual/trials/<name>/ (<name>.swproj opens in Studio; diag/*.png; recon/).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sw_pipeline as pipe  # noqa: E402
from run_param_search import Runner, keep_awake, load_config, parse_value  # noqa: E402

# columns of the comparison table: (key, label, lower is better?)
COMPARE = [
    ("recon_surf_mean_mm", "recon LOO mean (mm)", True),
    ("recon_surf_p95_mm", "recon LOO p95 (mm)", True),
    ("recon_oracle_mm", "recon oracle (mm)", True),
    ("diag_spacing_cv", "spacing CV", True),
    ("diag_spacing_min_ratio", "spacing min/median", False),
    ("diag_mode1_rough_mean", "mode 1 roughness", True),
    ("diag_mode2_rough_mean", "mode 2 roughness", True),
    ("diag_mode3_rough_mean", "mode 3 roughness", True),
    ("diag_normal_flip_frac", "normal flips (frac)", True),
    ("generalization_K_mm", "generalization (mm)", True),
    ("specificity_K_mm", "specificity (mm)", True),
    ("compactness_K", "compactness 5 modes", False),
    ("landmark_transfer_mm", "landmark transfer (mm)", True),
    ("optimize_time_s", "optimize time (s)", True),
]


def region_keys(cfg) -> list[tuple[str, str, bool]]:
    out = []
    for r in cfg.get("diagnostics", {}).get("regions", {}):
        out.append((f"diag_{r}_spacing_cv", f"{r} spacing CV", True))
        for m in (1, 2, 3):
            out.append((f"diag_{r}_mode{m}_rough_mean", f"{r} mode {m} roughness", True))
    return out


def manual_cfg(cfg: dict) -> dict:
    c = dict(cfg)
    man = cfg.get("manual", {})
    c["study_name"] = man.get("study_name", cfg["study_name"].split("_v")[0] + "_manual")
    return c


def resolve_trial(cfg: dict, spec: str) -> Path:
    """Trial folder from 'f03_rw_5' (manual study), 'tibia_R_v4_stageB/A0051_P512' (any study in
    runs/), or a path to a trial folder / its .swproj."""
    p = Path(spec)
    if p.suffix == ".swproj":
        p = p.parent
    if p.is_dir() and pipe.project_file(p).exists():
        return p.resolve()
    out_root = (Path(cfg["_config_dir"]) / cfg["output_dir"]).resolve()
    cands = [out_root / spec.split("/")[0] / "trials" / spec.split("/")[1]] if "/" in spec else []
    cands.append(out_root / manual_cfg(cfg)["study_name"] / "trials" / spec)
    for c in cands:
        if pipe.project_file(c).exists():
            return c
    raise SystemExit(f"model '{spec}' not found (looked in {[str(c) for c in cands]})")


def load_variant(study_dir: Path, name: str) -> dict:
    f = study_dir / "trials" / name / "result.json"
    if not f.exists():
        raise SystemExit(f"base variant '{name}' not found ({f})")
    return json.loads(f.read_text())


def base_params(cfg: dict, study_dir: Path, base: str) -> tuple[dict, dict, dict]:
    """(groom params, optimize params, base result or {})."""
    groom = {k: v["fixed"] for k, v in cfg["search_space"]["groom"].items() if "fixed" in v}
    if base == "defaults":
        return groom, dict(cfg["manual"]["defaults"]), {}
    r = load_variant(study_dir, base)
    opt = {k[9:]: v for k, v in r.items() if k.startswith("optimize.")}
    if "starting_regularization_frac" in opt:  # absolute values were derived: drop them
        opt.pop("starting_regularization", None)
        opt.pop("ending_regularization", None)
    groom = {k[6:]: v for k, v in r.items() if k.startswith("groom.")} or groom
    return groom, opt, r


def apply_sets(opt: dict, sets: list[str]) -> dict:
    opt = dict(opt)
    for s in sets:
        k, v = s.split("=", 1)
        opt[k.strip()] = parse_value(v.strip())
    if any(s.split("=")[0].strip() in ("starting_regularization", "ending_regularization") for s in sets):
        opt.pop("starting_regularization_frac", None)
        opt.pop("regularization_ratio", None)
    if opt.get("multiscale") is True:
        opt.setdefault("multiscale_particles", 32)
    elif "multiscale_particles" in opt and opt.get("multiscale") is False:
        opt.pop("multiscale_particles")
    return opt


def fmt(v):
    if v is None or v == "":
        return "-"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3f}"


def compare_table(cfg, rows: list[tuple[str, dict]]) -> str:
    keys = COMPARE[:3] + region_keys(cfg) + COMPARE[3:]
    head = "| metric | " + " | ".join(n for n, _ in rows) + " |"
    lines = [head, "|---" * (len(rows) + 1) + "|"]
    base_r = rows[0][1]
    for key, label, lower in keys:
        cells = []
        for i, (_, r) in enumerate(rows):
            c = fmt(r.get(key))
            if i > 0 and r.get(key) not in (None, "") and base_r.get(key) not in (None, ""):
                better = (float(r[key]) < float(base_r[key])) == lower
                if abs(float(r[key]) - float(base_r[key])) > 1e-9:
                    c += " (+)" if better else " (-)"
            cells.append(c)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def changed(base_opt: dict, opt: dict) -> dict:
    return {k: v for k, v in opt.items() if base_opt.get(k) != v}


def summary(cfg, study_dir: Path) -> None:
    rows = []
    for f in sorted((study_dir / "trials").glob("*/result.json")):
        r = json.loads(f.read_text())
        rows.append((str(r["trial"]), r))
    if not rows:
        print("no variants yet")
        return
    print(compare_table(cfg, rows))
    print("\n(+)/(-): better/worse than the first column")
    for name, r in rows:
        print(f"  {name}: base={r.get('base', '-')}  changes={r.get('changes', '-')}  status={r['status']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--name", help="variant name (folder name), e.g. f02_init3000")
    ap.add_argument("--base", default="defaults", help="'defaults' or the name of an earlier variant")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="changed parameters")
    ap.add_argument("--grid", default=None, metavar="KEY=V1,V2,...",
                    help="run one variant per value (sequentially), named <name>_<value>")
    ap.add_argument("--particles", type=int, default=None, help="shortcut for number_of_particles")
    ap.add_argument("--note", default="", help="why: the problem seen in the base")
    ap.add_argument("--no-recon", action="store_true", help="skip the LOO reconstruction (faster)")
    ap.add_argument("--summary", action="store_true", help="print the table of all variants and exit")
    args = ap.parse_args(argv)

    cfg = manual_cfg(load_config(args.config))
    if args.no_recon:
        cfg["reconstruction"] = dict(cfg.get("reconstruction", {}), enabled=False)
    if args.summary:
        out_root = (Path(cfg["_config_dir"]) / cfg["output_dir"]).resolve()
        summary(cfg, out_root / cfg["study_name"])
        return 0
    if not args.name:
        ap.error("--name is required")

    keep_awake()
    runner = Runner(cfg, smoke=False, stage="A")
    groom_p, b_opt, b_res = base_params(cfg, runner.study_dir, args.base)
    sets = list(args.set) + ([f"number_of_particles={args.particles}"] if args.particles else [])
    jobs = [(args.name, sets)]
    if args.grid:
        k, vals = args.grid.split("=", 1)
        jobs = [(f"{args.name}_{v}", sets + [f"{k}={v}"]) for v in vals.split(",")]

    done = []
    for name, s in jobs:
        if (runner.study_dir / "trials" / name / "result.json").exists():
            print(f"variant {name} already exists - pick another name (or delete its folder)")
            continue
        opt = apply_sets(b_opt, s)
        ch = changed(b_opt, opt)
        runner.run_one(name, groom_p, opt, extra={"base": args.base, "changes": json.dumps(ch),
                                                    "note": args.note})
        done.append((name, load_variant(runner.study_dir, name), ch))

    if not done:
        return 1
    rows = ([(args.base, b_res)] if b_res else []) + [(n, r) for n, r, _ in done]
    table = compare_table(cfg, rows)
    print("\n" + table + "\n(+)/(-): better/worse than " + (args.base if b_res else "the first column"))
    log = runner.study_dir / "tuning_log.md"
    with pipe.file_lock(log.with_suffix(".lock")), open(log, "a", encoding="utf-8") as f:
        f.write(f"\n## {', '.join(n for n, _, _ in done)}  ({datetime.now():%Y-%m-%d %H:%M})\n\n")
        f.write(f"- base: `{args.base}`\n- why: {args.note or '-'}\n")
        for n, r, ch in done:
            f.write(f"- `{n}`: changes {ch}, status {r['status']}, "
                    f"folder `trials/{n}` (diag/*.png for the pictures)\n")
        f.write("\n" + table + "\n\nobservation / decision: \n")
    print(f"\nlogged to {log}  (add your observation from Studio under 'observation / decision')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
