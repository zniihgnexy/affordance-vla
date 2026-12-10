"""Score methods on the S5 offline benchmark and compare them in pairs (pure Python on the record files).

Each method is a directory of `<cell>_<index>.json` prediction files (`s5_bench.py`); the truth files and the frame list
come from the benchmark root. Writes `<out>/scores.json` and prints a table.

  python scripts/affordance/s5_bench_score.py --root $W/runs/rc365_category/s5_bench_v1 \
      --method b_geo=$W/runs/rc365_category/s5_2_reg_v1/preds/b_geo --method s32=<dir> --reference s32 \
      --out $W/runs/rc365_category/s5_2_reg_v1/scores
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from affordance_vla.affordance import s5_score as sc
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]


def names_of(manifest: dict, cell: str, truth_dir: Path | None) -> list[str]:
    """The benchmark frames of a cell (from the manifest), or the files of a truth directory (development frames)."""
    if truth_dir is not None:
        return sorted(p.stem for p in truth_dir.glob(f"{cell}_*.json"))
    return [f["name"] for f in manifest["frames"] if f["cell"] == cell]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="the benchmark root (manifest.json, truth/)")
    ap.add_argument("--method", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--reference", help="method the others are paired against (difference = method - reference)")
    ap.add_argument("--registered", default="configs/affordance/s5_score.yaml")
    ap.add_argument("--cells", nargs="*", help="default: the registered main and auxiliary cells")
    ap.add_argument("--truth-subdir", help="score the frames of <root>/<this> instead of the manifest (truth_dev)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    reg = load_config(REPO / args.registered)
    root = Path(args.root)
    manifest = json.loads((root / "manifest.json").read_text())
    truth_dir = root / (args.truth_subdir or "truth")
    cells = args.cells or [*reg["cells"]["main"], *reg["cells"]["auxiliary"]]
    methods = dict(m.split("=", 1) for m in args.method)
    result: dict = {"registered": args.registered, "benchmark_commit": manifest["commit"], "cells": {}}
    for cell in cells:
        names = names_of(manifest, cell, truth_dir if args.truth_subdir else None)
        rows = {m: sc.load_rows(d, truth_dir, names) for m, d in methods.items()}
        entry = {"summary": {m: sc.summarize(r) for m, r in rows.items()}, "paired": {}, "rows": rows}
        if args.reference:
            entry["paired"] = {m: sc.paired(rows[m], rows[args.reference]) for m in methods if m != args.reference}
        if cell == reg["pass_line"]["cell"]:
            entry["pass_line"] = {m: sc.pass_line(entry["summary"][m], reg["pass_line"]) for m in methods}
        result["cells"][cell] = entry
        for m, s in entry["summary"].items():
            print(
                f"{cell:12s} {m:12s} n={s['n']} hit3={s['hit3_rate']:.3f} wrong={s['wrong_rate']:.3f} "
                f"offset={s['counts']['offset']} med_err={s['error_cm_median']} no_record={s['n_no_record']}"
            )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
