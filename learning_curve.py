"""
Learning curve: how does the reconstruction error of unseen bones depend on the number of
training bones? A curve that still falls at the full training set means more data would help;
a flat curve means the landmarks / the method are the limit.

For each repeat r (random seed r):
  1. `--test-size` bones are drawn as the test set; they are never used for training in that repeat,
  2. the other bones are shuffled, and for every size N in `--sizes` the first N of them train a
     new ShapeWorks model (nested subsets: 5 ⊂ 8 ⊂ 12 ⊂ ...), with the candidate's optimize settings,
  3. the test bones are reconstructed from their landmarks with each model (same method as
     kfold_eval.py) -> errors at every N on the SAME test bones (paired along the curve),
  4. with --external (tibia): the 26 VSD bones are reconstructed too (a fixed test set for all
     repeats and sizes).

  python learning_curve.py --config configs/tibia.json --candidate t10_rw8_it8000_ms0 --repeats 0 1 \
      --sizes 5 8 12 16 20 23 --test-size 5 --external
  python learning_curve.py --config configs/tibia.json --summarize           # table + plot

Mixed data (configs/tibiamix.json): --pool REGEX restricts test bones and added bones to the
matching names, --always REGEX puts the matching bones in EVERY training set; sizes then count the
added pool bones (0 allowed). Example - how many VSD bones must be added to the 30 Keast bones:
  python learning_curve.py --config configs/tibiamix.json --candidate defaults --set ... \
      --always cortical-remesh --pool _Tibia_R --sizes 0 3 6 10 15 21 --test-size 5 --label keast_plus_vsd

Candidate: 'defaults', a manual variant, or <study>/<trial> (as in kfold_eval.py); --set overrides.
A finished (repeat, size) is skipped, so an interrupted run continues where it stopped.

Output: runs/<bone>_learning/<label>/rep<r>/N<n>/ (<label>_r<r>_N<n>.swproj, recon/, recon_external/),
runs/<bone>_learning/learning_rows.csv (one row per repeat x size), and with --summarize
learning_summary.csv, learning_errors_per_bone.csv, learning_curve.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import recon_eval  # noqa: E402
import sw_pipeline as pipe  # noqa: E402
from external_test import append_summary, bone_of, groom_test_set  # noqa: E402
from kfold_eval import candidate_params, subset_project  # noqa: E402
from run_param_search import Runner, keep_awake, load_config  # noqa: E402
from run_variant import apply_sets, manual_cfg  # noqa: E402


def split(names: list[str], test_size: int, seed: int) -> tuple[list[str], list[str]]:
    """Test bones and the shuffled training pool of one repeat (names: the pool only)."""
    order = [str(n) for n in np.random.default_rng(1000 + seed).permutation(sorted(names))]
    return sorted(order[:test_size]), order[test_size:]


def targets_of(gfile: Path, subj: dict, names: list[str]) -> list[dict]:
    out = []
    for n in names:
        r = subj[n]
        out.append({"name": n,
                    "landmarks": np.loadtxt(gfile.parent / r["landmarks_file_1"].replace("\\", "/"), ndmin=2)[:, :3],
                    "mesh": (gfile.parent / r["groomed_1"].replace("\\", "/")).resolve()})
    return out


def run(cfg: dict, spec: str, sets: list[str], sizes: list[int], repeats: list[int], test_size: int,
        external: bool, rc: dict, out_root: Path, pool_re: str | None = None, always_re: str | None = None,
        label: str | None = None) -> None:
    import re
    kcfg = dict(manual_cfg(cfg))
    kcfg["study_name"] = f"{bone_of(cfg)}_kfold"          # share the groom cache with kfold_eval
    kcfg["reconstruction"] = dict(cfg.get("reconstruction", {}), enabled=False)
    runner = Runner(kcfg, smoke=False, stage="A")
    groom_p = {k: v["fixed"] for k, v in cfg["search_space"]["groom"].items() if "fixed" in v}
    gfile = runner.groom(groom_p)
    subj = {r["name"]: r for r in json.loads(gfile.read_text(encoding="utf-8"))["data"]}
    opt_p = apply_sets(candidate_params(cfg, spec), sets)
    sw_opt, derived = runner.to_shapeworks(opt_p, groom_p)
    label = label or spec.replace("/", "__") + f"_P{opt_p['number_of_particles']}"
    always = sorted(n for n in subj if always_re and re.search(always_re, n))
    pool_names = [n for n in subj if n not in always and (not pool_re or re.search(pool_re, n))]
    ext_targets = None
    if external:
        test_dir = (Path(cfg["_config_dir"]) / cfg.get("external_test", {}).get("dir", "")).resolve()
        ext_targets = groom_test_set(cfg, test_dir, (Path(cfg["_config_dir"]) / cfg["output_dir"]).resolve()
                                     / f"{bone_of(cfg)}_external")
    pool_max = len(pool_names) - test_size
    bad = [n for n in sizes if n > pool_max or n + len(always) < 3]
    if bad:
        raise SystemExit(f"sizes {bad} impossible: pool of {len(pool_names)} bones, test size {test_size}, "
                         f"{len(always)} always in training -> {max(0, 3 - len(always))}..{pool_max}")
    cdir = out_root / label
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "candidate.json").write_text(json.dumps({"candidate": spec, "optimize": opt_p,
                                                     "shapeworks_optimize": sw_opt, **derived,
                                                     "test_size": test_size, "always_in_training": always,
                                                     "pool": sorted(pool_names)}, indent=2))
    lam = float(rc["primary_lambda"])
    for r in repeats:
        test, pool = split(pool_names, test_size, r)
        for n in sorted(sizes):
            train = sorted(always + pool[:n])
            ndir = cdir / f"rep{r}" / f"N{n}"
            done = ndir / "row.json"
            if done.exists():
                print(f"[{label}] repeat {r}, N={n}: already done", flush=True)
                continue
            t0 = time.time()
            print(f"[{label}] repeat {r}, N={n}: optimize on {len(train)} bones, test {test}", flush=True)
            tag = f"lc_t{test_size}_r{r}_N{n}" + (f"_{label}" if always or pool_re else "")
            sub = subset_project(gfile, train, tag)
            proj, t_opt = pipe.run_optimize(sub, sw_opt, ndir, runner.exe, runner.timeouts["optimize"],
                                            name=f"{label}_r{r}_N{n}")
            _, s_int = recon_eval.reconstruct_new(proj, targets_of(gfile, subj, test), ndir / "recon", **rc)
            row = {"model": f"{label}_r{r}_N{n}", "label": label, "repeat": r, "n_train": n,
                   "n_train_total": len(train),
                   "test_bones": " ".join(test), "train_bones": " ".join(train),
                   "internal_mm": s_int["surf_mean_mm"], "internal_mean_shape_mm": s_int.get("mean_shape_mm"),
                   "optimize_time_s": round(t_opt, 1)}
            for k, v in s_int.items():
                if k.startswith("surf_mean_lam"):
                    row[f"internal_{k[5:]}"] = v
            if ext_targets is not None:
                _, s_ext = recon_eval.reconstruct_new(proj, ext_targets, ndir / "recon_external", **rc)
                row.update({"external_mm": s_ext["surf_mean_mm"], "external_mean_shape_mm": s_ext.get("mean_shape_mm")})
                for k, v in s_ext.items():
                    if k.startswith("surf_mean_lam"):
                        row[f"external_{k[5:]}"] = v
            done.write_text(json.dumps(row, indent=2))
            append_summary(out_root / "learning_rows.csv", row)
            print(f"[{label}] repeat {r}, N={n}: test {row['internal_mm']:.3f} mm"
                  + (f", VSD {row['external_mm']:.3f} mm" if "external_mm" in row else "")
                  + f"  (lambda {lam:g}, {(time.time() - t0) / 60:.1f} min)", flush=True)


def summarize(out_root: Path, lam: float) -> None:
    """Mean +- SD over repeats per size, paired differences to the largest size, plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = out_root / "learning_rows.csv"
    if not path.exists():
        raise SystemExit(f"no results in {out_root}")
    rows = list(csv.DictReader(open(path, newline="")))
    per_bone = []
    for lab in sorted({r["label"] for r in rows}):
        for r in rows:
            if r["label"] != lab:
                continue
            ndir = out_root / lab / f"rep{r['repeat']}" / f"N{r['n_train']}"
            for test, sub in (("internal", "recon"), ("external", "recon_external")):
                f = ndir / sub / "errors.csv"
                if f.exists():
                    for e in csv.DictReader(open(f, newline="")):
                        if e["method"] == "ssm_fit" and float(e["lam"]) == lam:
                            per_bone.append({"label": lab, "test": test, "repeat": int(r["repeat"]),
                                             "n_train": int(r["n_train"]), "bone": e["subject"],
                                             "surf_mean_mm": float(e["surf_mean"])})
    with open(out_root / "learning_errors_per_bone.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_bone[0]))
        wr.writeheader()
        wr.writerows(per_bone)

    summ = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lab in sorted({p["label"] for p in per_bone}):
        for test, colour in (("internal", "#1f5fbf"), ("external", "#d98c00")):
            pts = [p for p in per_bone if p["label"] == lab and p["test"] == test]
            if not pts:
                continue
            sizes = sorted({p["n_train"] for p in pts})
            nmax = sizes[-1]
            # repeat means (one value per repeat and size), paired against the largest size
            rep = {(p["repeat"], p["n_train"]): [] for p in pts}
            for p in pts:
                rep[(p["repeat"], p["n_train"])].append(p["surf_mean_mm"])
            means, sds = [], []
            for n in sizes:
                v = np.array([np.mean(rep[(r, n)]) for r in sorted({k[0] for k in rep}) if (r, n) in rep])
                d = np.array([np.mean(rep[(r, n)]) - np.mean(rep[(r, nmax)])
                              for r in sorted({k[0] for k in rep}) if (r, n) in rep and (r, nmax) in rep])
                se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
                means.append(v.mean())
                sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
                summ.append({"label": lab, "test": test, "n_train": n, "repeats": len(v),
                             "mean_mm": round(float(v.mean()), 4), "sd_over_repeats_mm": round(sds[-1], 4),
                             f"diff_to_N{nmax}_mm": round(float(d.mean()), 4) if len(d) else None,
                             "ci95_low": round(float(d.mean() - 1.96 * se), 4) if len(d) > 1 else None,
                             "ci95_high": round(float(d.mean() + 1.96 * se), 4) if len(d) > 1 else None})
            name = {"internal": "held-out bones (same dataset)", "external": "VSD bones (other dataset)"}[test]
            ax.errorbar(sizes, means, yerr=sds, marker="o", capsize=3, color=colour, label=f"{name}")
    cols = list(dict.fromkeys(k for s in summ for k in s))
    with open(out_root / "learning_summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(summ)
    mixed = any(r.get("n_train_total") not in (None, "", r["n_train"]) for r in rows)
    ax.set_xlabel("number of added pool bones (on top of the bones always in training)" if mixed
                  else "number of training bones")
    ax.set_ylabel(f"mean surface distance (mm), lambda {lam:g}")
    ax.set_title(f"Learning curve ({out_root.name.split('_')[0]}), mean +- SD over repeats")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_root / "learning_curve.png", dpi=150)
    print(f"{'label':28s} {'test':9s} {'N':>3s} {'reps':>4s} {'mean':>7s} {'SD':>6s}  diff to largest N [95% CI]")
    for s in summ:
        dk = [k for k in s if k.startswith("diff_to_N")][0]
        ci = f"[{s['ci95_low']:+.3f}, {s['ci95_high']:+.3f}]" if s["ci95_low"] is not None else ""
        print(f"{s['label']:28s} {s['test']:9s} {s['n_train']:3d} {s['repeats']:4d} {s['mean_mm']:7.3f} "
              f"{s['sd_over_repeats_mm']:6.3f}  " + (f"{s[dk]:+.3f} {ci}" if s[dk] is not None else ""))
    print(f"\n{out_root / 'learning_summary.csv'}\n{out_root / 'learning_curve.png'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--candidate", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override parameters")
    ap.add_argument("--sizes", nargs="+", type=int, default=[5, 8, 12, 16, 20, 23])
    ap.add_argument("--repeats", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--test-size", type=int, default=5)
    ap.add_argument("--external", action="store_true", help="also reconstruct the external test set (tibia VSD)")
    ap.add_argument("--pool", default=None, help="regex: only these bones are test bones / added bones")
    ap.add_argument("--always", default=None, help="regex: these bones are in every training set")
    ap.add_argument("--label", default=None, help="name of the output folder (default: candidate_P<n>)")
    ap.add_argument("--summarize", action="store_true", help="table + plot of finished results and exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cdir = Path(cfg["_config_dir"])
    out_root = (cdir / cfg["output_dir"]).resolve() / f"{bone_of(cfg)}_learning"
    rc = recon_eval.settings(cfg.get("reconstruction", {}), cdir)
    if args.summarize:
        summarize(out_root, float(rc["primary_lambda"]))
        return 0
    if not args.candidate:
        ap.error("--candidate is required")
    keep_awake()
    run(cfg, args.candidate, args.set, args.sizes, args.repeats, args.test_size, args.external, rc, out_root,
        args.pool, args.always, args.label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
