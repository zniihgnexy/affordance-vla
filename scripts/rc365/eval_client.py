"""One evaluation client: episodes of one (task, condition) cell against a running starVLA policy server.

Run in the robocasa365 environment (see scripts/rc365/run_eval_base_gpu.sh, which starts the server and many of
these). Episodes already in the output file are skipped, so a restarted job continues where it stopped.

  PYTHONPATH=<starVLA snapshot>:. "$RC365_PYTHON" scripts/rc365/eval_client.py --task OpenDrawer --condition A \
      --start 0 --stop 5 --port 5600 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.sim import rc365_eval  # noqa: E402


def done_indices(path: Path, task: str, condition: str, given: str | None = None) -> set[int]:
    """Episodes of the cell already in the results (with a plan: those that were given the same plan)."""
    if not path.exists():
        return set()
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {r["index"] for r in rows if r["task"] == task and r["condition"] == condition
            and r.get("plan_given") == given}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--condition", required=True, choices=sorted(rc365_eval.CONDITIONS))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--base-seed", type=int, default=1234)
    parser.add_argument("--n-act", type=int, default=8, help="actions executed per policy query")
    parser.add_argument("--videos-per-cell", type=int, default=3)
    parser.add_argument("--probes", default="", help="comma-separated recorders (affordance_vla.sim.rc365_probe)")
    parser.add_argument("--plan-mode", choices=["A", "D", "F", "M", "none"],
                        help="AFFO-20: give the policy the ground-truth plan (none: only measure, give nothing)")
    parser.add_argument("--plan-given", choices=["true", "moved"], default="true")
    parser.add_argument("--plan-stats", type=Path, help="plan_stats json (build_plan_stats.py); needed by --plan-mode")
    parser.add_argument("--plan-shift", type=float, default=0.10, help="metres the contact moves, --plan-given moved")
    parser.add_argument("--record-pose", type=int, default=0,
                        help="AFFO-59: 1 = also record the gripper pose (trace_quat, first_event_pose); default off")
    parser.add_argument("--plan-source", choices=["oracle", "predicted"], default="oracle",
                        help="AFFO-60: predicted = the plan from a learned map's record (--plan-preds)")
    parser.add_argument("--plan-preds", type=Path, help="folder of <task>_<seed>.json (s3_2_predict_plans.py)")
    parser.add_argument("--record-states", type=int, default=0, help="write the states of the first N episodes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    given = args.plan_given if args.plan_mode else None
    plan_settings = None
    if args.plan_mode:
        plan_settings = {"stats": json.loads(args.plan_stats.read_text()), "mode": args.plan_mode, "given": given,
                         "shift_m": args.plan_shift, "record_pose": bool(args.record_pose)}
        if args.plan_source == "predicted":
            plan_settings |= {"source": "predicted", "preds": args.plan_preds}

    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "episodes.jsonl"
    todo = [i for i in range(args.start, args.stop)
            if i not in done_indices(results, args.task, args.condition, given)]
    if not todo:
        print(f"{args.task} {args.condition} {args.start}:{args.stop} already done")
        return
    policy = rc365_eval.ServerPolicy(args.host, args.port)
    try:
        records = rc365_eval.run_cell(
            args.task, args.condition, todo, policy, args.base_seed, args.n_act, results,
            video_dir=args.out / "videos", videos_per_cell=args.videos_per_cell,
            probe_names=[name for name in args.probes.split(",") if name], plan_settings=plan_settings,
            record_states=args.record_states, state_dir=args.out / "states",
        )
    finally:
        policy.close()
    wins = sum(r["success"] for r in records)
    print(f"{args.task} {args.condition} {args.start}:{args.stop}: {wins}/{len(records)} succeeded")


if __name__ == "__main__":
    main()
