"""S5-2, route B: category registration on the S5 benchmark frames (CPU, no simulator).

  b_geo     the main entry: the two depth maps only (`s5_bench.load_inputs`); no instance name, pose, segmentation
            or truth record is read. Candidates are the clusters above the counter; the best-fitting mug is registered.
  b_oracle  the upper bound of the registration itself: the target's own points (the simulator's segmentation
            mask) are registered; this is the only mode that reads `target_mask`.

Writes one prediction file per frame (`<out>/<cell>_<index>.json`, layout of `s5_bench.py`; `info` holds the fit) and
`<out>/run_config.json`. Parameters: `configs/affordance/s5_register.yaml`.

  python scripts/affordance/s5_2_register.py --mode b_geo --root $W/runs/rc365_category/s5_bench_v1 \
      --out $W/runs/rc365_category/s5_2_reg_v1/preds/b_geo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_register as cr
from affordance_vla.affordance import category_register_pred as crp
from affordance_vla.affordance import s5_bench as bench
from affordance_vla.config import git_commit, load_config

REPO = Path(__file__).resolve().parents[2]


def settings(cfg: dict):
    return (
        cr.RegisterConfig.from_dict(cfg["register"]),
        crp.ChoiceConfig.from_dict(cfg.get("choice", {})),
        crp.FrameCalibration.from_dict(cfg.get("frame", {})),
        crp.ReadConfig.from_dict(cfg.get("read", {})),
    )


def run_geo(model, path: Path, cfg: dict) -> dict:
    """One frame from the inputs only."""
    rc, cc, cal, rd = settings(cfg)
    inputs = bench.load_inputs(path)
    points = cr.lift_views(inputs, rc)
    return crp.predict(model, points, rc, cc, cal, {"frame": path.stem}, rd)


def run_oracle(model, path: Path, cfg: dict) -> dict:
    """One frame from the target's own points (the simulator's mask): the registration's upper bound."""
    rc, cc, cal, rd = settings(cfg)
    frame = bench.load_frame(path)
    allpts = cr.lift_views(frame, rc)
    z_table = cr.table_height(allpts, rc)
    mine = cr.lift_views(frame, rc, [frame["target_mask"][v] for v in range(len(frame["depth"]))])
    mine = cr.above_table(mine, z_table, rc) if z_table is not None else mine
    cand = crp.single_candidate(mine, z_table, rc) if z_table is not None else None
    if cand is None:
        return {"record": None, "status": "no_target", "info": {"n_points": len(mine), "z_table": z_table}}
    return crp.register_candidate(
        model, cand, cal, {"frame": path.stem}, {"n_points": len(mine), "z_table": z_table}, rd
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["b_geo", "b_oracle"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--frames", default="frames", help="frames (the benchmark) or frames_dev (development)")
    ap.add_argument("--cells", nargs="*", default=["M_seen", "M_tall_thin"])
    ap.add_argument("--config", default="configs/affordance/s5_register.yaml")
    ap.add_argument("--model", default=None, help="mug_handle.npz (default: from configs/affordance/s5_bench.yaml)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    bench_cfg = load_config(REPO / "configs/affordance/s5_bench.yaml")
    work = Path(args.root).parents[2]  # $W/runs/rc365_category/<bench> -> $W
    model = cat.load_model(Path(args.model) if args.model else work / bench_cfg["models"]["mug_handle"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(
        json.dumps({"mode": args.mode, "frames": args.frames, "config": cfg, "commit": git_commit(REPO)}, indent=1)
    )
    run = run_geo if args.mode == "b_geo" else run_oracle
    files = sorted((Path(args.root) / args.frames).glob("*.npz"))
    for path in files:
        if path.stem.rsplit("_", 1)[0] in args.cells:
            (out / f"{path.stem}.json").write_text(json.dumps(run(model, path, cfg)))
    print(args.mode, "->", out)


if __name__ == "__main__":
    main()
