"""Completability of every S4-0 condition by demonstration replay (AFFO-62; CPU only, at most `--procs` simulators).

For each cell of the conditions file, the first `--demos` pretrain demonstrations of its task are put into the cell's
scene (object or handle swapped, see affordance_vla/sim/rc365_feasibility.py): `--mode replay` replays the recorded
actions open loop (a conservative test: a demonstration cannot adapt to a new shape), `--mode goal` sets the
demonstration's last state and asks the task's own success check (can the goal hold for this object?).
Writes <out>/<mode>.jsonl (one line per case, restartable) and <out>/feasibility_<mode>.json (rate per cell, and the
rate relative to the platform's seen cell).

  source envs/server/project_env.sh rc365
  python scripts/rc365/s4_0_feasibility.py --conditions configs/rc365/s4_0/conditions.yaml \
      --out $W/runs/rc365_category/s4_0_v1/feasibility [--demos 30 --procs 12 --cells M_seen M_tall_thin]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.rc365_stats import wilson  # noqa: E402
from affordance_vla.sim.rc365_variants import Variant, load_variants  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
CHUNK = 5  # demonstrations per worker call (one simulator build each)


def work(args: tuple[str, str, str, list[int], str]) -> list[dict]:
    conditions, label, robocasa, indices, mode = args
    from affordance_vla.sim.rc365_feasibility import run_cell

    variant = load_variants(conditions, [label])[0]
    return run_cell(W / "data/robocasa365", Path(robocasa), variant, indices, mode)


def rates(rows: list[dict], plain: dict[str, str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for label in sorted({r["cell"] for r in rows}):
        mine = [r for r in rows if r["cell"] == label]
        wins = sum(r["success"] for r in mine)
        out[label] = {"n": len(mine), "wins": wins, "rate": wins / len(mine),
                      "wilson95": [round(x, 3) for x in wilson(wins, len(mine))],
                      "errors": sum("error" in r for r in mine)}
    for label, entry in out.items():
        base = out.get(plain.get(label, ""))
        entry["relative_to_plain"] = round(entry["rate"] / base["rate"], 3) if base and base["rate"] else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demos", type=int, default=30)
    parser.add_argument("--procs", type=int, default=12, help="simulator processes at once (project cap 12 here)")
    parser.add_argument("--cells", nargs="*", help="labels like M_seen; default all")
    parser.add_argument("--mode", choices=["replay", "goal"], default="replay")
    args = parser.parse_args()
    if args.procs > 12:
        raise SystemExit("AFFO-62 allows at most 12 simulator processes")

    variants: list[Variant] = load_variants(args.conditions, args.cells)
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / f"{args.mode}.jsonl"
    rows = [json.loads(line) for line in results.read_text().splitlines() if line.strip()] if results.exists() else []
    done = {(r["cell"], r["demo"]) for r in rows}
    robocasa = Path(os.environ.get("ROBOCASA_DIR", W / "repos/robocasa365")) / "robocasa"
    jobs = []
    for v in variants:
        todo = [i for i in range(args.demos) if (v.label, i) not in done]
        jobs += [(args.conditions, v.label, str(robocasa), todo[k:k + CHUNK], args.mode)
                 for k in range(0, len(todo), CHUNK)]
    print(f"{len(jobs)} jobs, {args.procs} processes", flush=True)
    with ProcessPoolExecutor(args.procs, mp_context=mp.get_context("spawn")) as pool:
        for chunk in pool.map(work, jobs):
            with results.open("a") as handle:
                for row in chunk:
                    handle.write(json.dumps(row) + "\n")
            rows += chunk
            print(chunk[0]["cell"], sum(r["success"] for r in chunk), "/", len(chunk), flush=True)
    plain = {v.label: f"{v.platform}_seen" for v in load_variants(args.conditions)}
    summary = rates(rows, plain)
    (args.out / f"feasibility_{args.mode}.json").write_text(json.dumps(summary, indent=2))
    for label, entry in summary.items():
        print(f"{label:22s} {entry['wins']}/{entry['n']} = {entry['rate']:.2f}  vs plain {entry['relative_to_plain']}")


if __name__ == "__main__":
    main()
