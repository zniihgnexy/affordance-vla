"""One S5-1 evaluation client: episodes of one cell for one group, against a running policy server (AFFO-66).

Groups (configs/rc365/s5_1/eval.yaml): C0 (no plan; the oracle only measures), I-GT and K-GT (the category-level plan moved
onto the test instance, `rc365_plan_feed_cat.CategoryPlanFeed`), K-Pred (the plan from the map head's record,
`CategoryPredictedFeed`). Scenes and seeds are S4-0's (`rc365_variants.VariantEnv`, `episode_seed(base_seed, task, index)`), so
every group meets the same kitchen, robot pose and object in every episode index.

Every episode is recorded: the failure gallery's two videos, track and 16-step chunks, camera matrices
(rc365_gallery.py), and the simulator states, actions and plan queries (rc365_plan_feed.StateRecorder, `replay/`). Started by
scripts/rc365/s5_1_eval.py; by hand (robocasa365 environment, server on <port>):
  PYTHONPATH=<starVLA snapshot>:. "$RC365_PYTHON" scripts/rc365/s5_1_client.py --group K-GT --cell M_seen --start 0 --stop 2 \
      --port 5600 --base-seed 4000 --models <s4_1 model dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.affordance import category as cat  # noqa: E402
from affordance_vla.sim import rc365_eval  # noqa: E402
from affordance_vla.sim.rc365_gallery import GalleryRecorder, RecordingPolicy  # noqa: E402
from affordance_vla.sim.rc365_plan_feed import StateRecorder  # noqa: E402
from affordance_vla.sim.rc365_plan_feed_cat import CategoryPlanFeed, CategoryPredictedFeed  # noqa: E402
from affordance_vla.sim.rc365_policy_io import episode_seed  # noqa: E402
from affordance_vla.sim.rc365_variants import VariantEnv, load_variants  # noqa: E402

GROUPS = {"C0": "none", "I-GT": "F", "K-GT": "F", "K-Pred": "F", "K-Pred-Reg": "F",
          "K-GT-Dwrong": "F", "K-GT-Dnone": "F"}  # group -> the way the plan reaches the model
EDITS = {"K-GT-Dwrong": "wrong", "K-GT-Dnone": "none"}  # AFFO-83 (S6-2): K-GT's plan with approach and closing turned 90 deg / zeroed
PREDICTED = ("K-Pred", "K-Pred-Reg")  # the plan from a learned map's record (K-Pred-Reg: route B, AFFO-73)


def done_indices(path: Path, label: str) -> set[int]:
    if not path.exists():
        return set()
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {r["index"] for r in rows if r["condition"] == label}


def make_feed(group: str, models: dict, task: str, cell: str, preds: Path | None):
    if group not in GROUPS:
        raise SystemExit(f"group must be one of {sorted(GROUPS)}, got {group!r}")
    if group in PREDICTED:
        if preds is None:
            raise SystemExit(f"{group} needs --preds (the folder of <cell>_<seed>.json records)")
        return CategoryPredictedFeed(models, task, GROUPS[group], preds, cell)
    return CategoryPlanFeed(models, task, GROUPS[group], edit=EDITS.get(group))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", default=str(Path(__file__).resolve().parents[2] / "configs/rc365/s4_0/conditions.yaml"))
    parser.add_argument("--group", required=True, choices=sorted(GROUPS))
    parser.add_argument("--cell", required=True, help="label such as M_seen")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--base-seed", type=int, required=True)
    parser.add_argument("--n-act", type=int, default=8)
    parser.add_argument("--models", type=Path, required=True, help="folder of mug_handle.npz / drawer_handle.npz (S4-1)")
    parser.add_argument("--preds", type=Path, help="K-Pred: folder of <cell>_<seed>.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    variant = load_variants(args.conditions, [args.cell])[0]
    results = args.out / "episodes.jsonl"
    todo = [i for i in range(args.start, args.stop) if i not in done_indices(results, variant.label)]
    if not todo:
        print(f"{args.group} {variant.label} {args.start}:{args.stop} already done")
        return
    models = {k: cat.load_model(args.models / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    recorder = GalleryRecorder(args.out, variant.task, variant.label)
    states = StateRecorder(args.out / "replay" / variant.label)
    venv = VariantEnv(variant, recorder)
    policy = rc365_eval.ServerPolicy(args.host, args.port)
    wins = 0
    try:
        for index in todo:
            recorder.begin(index)
            feed = make_feed(args.group, models, variant.task, variant.label, args.preds)
            record = rc365_eval.run_episode(
                venv, RecordingPolicy(policy, recorder), episode_seed(args.base_seed, variant.task, index),
                rc365_eval.task_horizon(variant.task), args.n_act, plan=feed, recorder=states,
            )
            described = venv.describe()
            replay = states.save(f"{variant.task}_{index:03d}", record, feed.queries)
            record |= {"task": variant.task, "condition": variant.label, "group": args.group, "index": index,
                       "built": described, "gallery": recorder.finish(record, described),
                       "replay": str(replay.relative_to(args.out))}
            wins += record["success"]
            with results.open("a") as handle:
                handle.write(rc365_eval.record_line(record) + "\n")
    finally:
        recorder.close()
        policy.close()
        venv.close()
    print(f"{args.group} {variant.label} {args.start}:{args.stop}: {wins}/{len(todo)} succeeded")


if __name__ == "__main__":
    main()
