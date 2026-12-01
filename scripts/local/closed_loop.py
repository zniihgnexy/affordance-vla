"""Closed-loop simulator tests that run without any window (offscreen frames, CPU): the controller reads the
simulator, acts, and the task's own goal check decides. Run from the repository root with the env's python:

    python scripts/local/closed_loop.py libero-grasp --suite libero_object_swap --task 2 --shift 0.04
    python scripts/local/closed_loop.py libero-curve     # tasks x shifts from configs/sim/closed_loop.yaml

`libero-grasp` runs the plan-following scripted grasp on one task (--episodes N start states, grasp point moved by
--shift metres), `libero-curve` repeats it over several shifts for the curve "shift -> success rate". Results
(results.json, mp4 per filmed episode, the resolved config) go to a new folder under runs/closed_loop/.
To watch the same grasp live in a MuJoCo window (for a person, not for agents):
    bash scripts/local/sim.sh grasp --suite libero_object_swap --task 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from affordance_vla.config import load_config, resolved  # noqa: E402
from affordance_vla.sim.closed_loop_libero import prepare_libero  # noqa: E402
from affordance_vla.sim.closed_loop_sweep import libero_grasp_sweep, success_table  # noqa: E402


def new_run_dir(config: dict, name: str | None, command: str) -> Path:
    root = REPO / config["closed_loop"]["out_root"]
    folder = root / (name or f"{command}_{time.strftime('%Y%m%dT%H%M%S')}")
    folder.mkdir(parents=True, exist_ok=False)  # a finished run is never overwritten
    return folder


def print_table(rows: list[dict], keys: list[str]) -> None:
    for line in success_table(rows, keys):
        label = "  ".join(f"{key}={line[key]}" for key in keys)
        print(f"{label}: {line['wins']}/{line['n']} = {line['rate']:.0%}  (95% {line['low']:.0%}-{line['high']:.0%})")


def run_libero(args, config: dict, command: str, overrides: list[str]) -> None:
    section = config["closed_loop"]["libero"]
    suite = args.suite or section["suite"]
    config = load_config(args.config, overrides + [f"scene.suite={suite}"])
    if command == "libero-grasp":
        tasks = [args.task if args.task is not None else int(config["scene"]["task"])]
        shifts = [args.shift]
    else:
        tasks = args.tasks or section["tasks"]
        shifts = args.shifts or section["shifts_m"]
    episodes = list(range(args.episodes or int(section["episodes"])))
    folder = new_run_dir(config, args.name, command)
    (folder / "config.json").write_text(json.dumps(resolved(config, args.config, overrides, REPO), indent=1))
    prepare_libero(config)
    films = int(config["closed_loop"]["video_episodes"])
    rows = libero_grasp_sweep(config, suite, tasks, episodes, shifts, folder, films)
    print(f"\n[{suite}] scripted grasp to the plan's contact point, closed loop, task goal check:")
    print_table(rows, ["task", "shift_m"])
    print_table(rows, ["shift_m"])
    print(f"[done] {len(rows)} episodes in {folder}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("libero-grasp", "libero-curve"))
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "sim" / "closed_loop.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--suite", help="LIBERO suite (default: closed_loop.libero.suite)")
    parser.add_argument("--task", type=int, help="libero-grasp: task index")
    parser.add_argument("--tasks", type=int, nargs="+", help="libero-curve: task indices")
    parser.add_argument("--episodes", type=int, help="start states 0..N-1 per task and shift")
    parser.add_argument("--shift", type=float, default=0.0, help="libero-grasp: grasp point moved by this many metres")
    parser.add_argument("--shifts", type=float, nargs="+", help="libero-curve: shifts in metres")
    parser.add_argument("--name", help="run folder name under runs/closed_loop (default: command + time)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.overrides)
    run_libero(args, config, args.command, args.overrides)


if __name__ == "__main__":
    main()
