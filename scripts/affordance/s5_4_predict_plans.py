"""K-Pred, step 2 with a choice of record source (AFFO-73, S5-4): the map of every episode start -> the plan file the closed loop reads.

  --record-source head_2d        S5-1's path, unchanged (the default): `s5_1_predict_plans.py` (GPU, through the queue). Every other
                                 argument is passed on to it.
  --record-source category_reg   route B of S5-2 (B-geo, `pred:category_reg`): registration of the category map on the two depth maps
                                 (CPU, seconds). Reads the frames of S5-1's K-Pred (`<frames-run>/frames/<cell>_<seed>.npz`; the same
                                 episode-start frames, pixel hashes equal to S5-2's benchmark) and writes `<out>/plans/<cell>_<seed>.json`
                                 and `<out>/record_source.json`.

  python scripts/affordance/s5_4_predict_plans.py --record-source category_reg
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def run_category_reg(args: argparse.Namespace) -> None:
    from affordance_vla.affordance import category as cat
    from affordance_vla.affordance import s5_4_plans as plans
    from affordance_vla.config import git_commit, load_config

    cfg = load_config(REPO / args.config)
    bench = load_config(REPO / "configs/affordance/s5_bench.yaml")
    model = cat.load_model(W / bench["models"]["mug_handle"])
    out = W / args.out
    (out / "plans").mkdir(parents=True, exist_ok=True)
    head = {"record_source": "category_reg", "tier": "B-geo", "config": args.config, "model": bench["models"]["mug_handle"],
            "commit": git_commit(REPO)}
    (out / "record_source.json").write_text(json.dumps(head, indent=1))
    for path in sorted((W / args.frames_run / "frames").glob("*.npz")):
        if path.stem.rsplit("_", 1)[0] not in args.cells:
            continue
        target = out / "plans" / (path.stem + ".json")
        if target.exists():
            continue
        body = plans.plan_file(model, plans.load_inputs(path), plans.load_truth(path), cfg, head)
        target.write_text(json.dumps(body))
        print(path.stem, body["status"], body.get("chosen_to_gt_m"), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], add_help=False)
    ap.add_argument("--record-source", choices=("head_2d", "category_reg"), default="head_2d")
    ap.add_argument("--config", default="configs/affordance/s5_register.yaml")
    ap.add_argument("--frames-run", default="runs/rc365_category/s5_1_v1/kpred")
    ap.add_argument("--out", default="runs/rc365_category/s5_4_v1/kpred_reg")
    ap.add_argument("--cells", nargs="+", default=["M_seen", "M_tall_thin"])
    args, rest = ap.parse_known_args()
    if args.record_source == "head_2d":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        sys.argv = [sys.argv[0], *rest]
        import s5_1_predict_plans

        s5_1_predict_plans.main()
        return
    run_category_reg(args)


if __name__ == "__main__":
    main()
