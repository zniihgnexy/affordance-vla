"""One drawer scene: the interaction record (JSON) and its overlay picture (AFFO-45; server, CPU only).

Replays the saved initial state of one OpenDrawer demonstration, reads the target drawer's handle, builds the record
with the candidate grasps, sweeps the interaction sphere along the drawer's travel and writes `record.json` (and
`overlay.png`) under --out. Settings: configs/rc365_ring_drawer/sweep_v1.yaml.

  source envs/server/project_env.sh rc365
  "$RC365_PYTHON" scripts/rc365/ring_record.py --episode 0 [--out $W/runs/rc365_ring_drawer/sweep_v1/scenes/ep0000]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from affordance_vla.config import load_config, resolved
from affordance_vla.memory import record as rec
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.ring_overlay import draw_overlay
from affordance_vla.sim.ring_proxy import ProxyBuilder
from affordance_vla.sim.ring_truth import build_record

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rc365_ring_drawer/sweep_v1.yaml")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-overlay", action="store_true", help="the record only, no picture")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = Path(args.out) if args.out else work / cfg["out"] / "scenes" / f"ep{args.episode:04d}"
    out.mkdir(parents=True, exist_ok=True)
    ds = rc.dataset_dir(work / cfg["data_root"], cfg["task"], cfg["split"])
    env = rc.make_env(ds)
    rc.reset_to_episode(env, rc.load_episode(ds, args.episode, actions=False))
    meta = {"episode": args.episode, "task": cfg["task"], "split": cfg["split"], "config": cfg["name"],
            "seed": cfg["seed"]}
    record, part, shape, extra = build_record(env, cfg, ProxyBuilder(env), meta)
    rec.save(record, out / "record.json")
    print(f"record {out / 'record.json'}: {part.model_name}, refused {extra['refused']}")
    for name, f in extra["feasibility"].items():
        where = f"{f.min_part}, {f.min_blocker}"
        print(name, f"min {f.min_clearance * 100:.1f} cm at {f.min_at_progress:.2f} ({where})", f.feasible,
              f"open-width pre-grasp {f.clearance_open_q0 * 100:.1f} cm")
    if not args.no_overlay:
        q_cm = record.motion.q_target * 100
        title = f"episode {args.episode}: {part.drawer}, handle {part.model_name}, q* = {q_cm:.0f} cm"
        draw_overlay(env, part, record.motion, extra["grasps"], extra["feasibility"], cfg, out / "overlay.png", title)
        print(f"overlay {out / 'overlay.png'}")
    env.close()
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(resolved(cfg, args.config, args.set, REPO)))


if __name__ == "__main__":
    main()
