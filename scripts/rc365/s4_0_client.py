"""One S4-0 evaluation client: episodes of one cell of conditions.yaml against a running policy server (AFFO-62).

Every episode is recorded for the failure gallery (affordance_vla/sim/rc365_gallery.py) next to `episodes.jsonl`.
Started by scripts/rc365/s4_0_eval.py; to run one by hand (robocasa365 environment, server on <port>):
  PYTHONPATH=<starVLA snapshot>:. "$RC365_PYTHON" scripts/rc365/s4_0_client.py \
      --conditions configs/rc365/s4_0/conditions.yaml --cell M_seen --start 0 --stop 2 --port 5600 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.sim import rc365_eval  # noqa: E402
from affordance_vla.sim.rc365_gallery import GalleryRecorder, RecordingPolicy  # noqa: E402
from affordance_vla.sim.rc365_policy_io import episode_seed  # noqa: E402
from affordance_vla.sim.rc365_variants import VariantEnv, load_variants  # noqa: E402


def done_indices(path: Path, label: str) -> set[int]:
    if not path.exists():
        return set()
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {r["index"] for r in rows if r["condition"] == label}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", required=True)
    parser.add_argument("--cell", required=True, help="label such as M_seen")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--base-seed", type=int, required=True)
    parser.add_argument("--n-act", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    variant = load_variants(args.conditions, [args.cell])[0]
    results = args.out / "episodes.jsonl"
    todo = [i for i in range(args.start, args.stop) if i not in done_indices(results, variant.label)]
    if not todo:
        print(f"{variant.label} {args.start}:{args.stop} already done")
        return
    recorder = GalleryRecorder(args.out, variant.task, variant.label)
    venv = VariantEnv(variant, recorder)
    policy = rc365_eval.ServerPolicy(args.host, args.port)
    wins = 0
    try:
        for index in todo:
            recorder.begin(index)
            record = rc365_eval.run_episode(
                venv, RecordingPolicy(policy, recorder), episode_seed(args.base_seed, variant.task, index),
                rc365_eval.task_horizon(variant.task), args.n_act,
            )
            described = venv.describe()
            record |= {"task": variant.task, "condition": variant.label, "index": index, "built": described,
                       "gallery": recorder.finish(record, described)}
            wins += record["success"]
            with results.open("a") as handle:
                handle.write(rc365_eval.record_line(record) + "\n")
    finally:
        recorder.close()
        policy.close()
        venv.close()
    print(f"{variant.label} {args.start}:{args.stop}: {wins}/{len(todo)} succeeded")


if __name__ == "__main__":
    main()
