"""The labels of one replayed RoboCasa365 demonstration: the held grasps of the tracked objects (`kind: object`) or the
first touch of a handle or knob with the motion that follows (`kind: part`; the spec may name the
`joint_suffix` of the joint to record, AFFO-20). One function for the server extraction
(`scripts/data/rc365_extract.py`) and the Mac demo (`scripts/local/rc365.py`), so both produce the same record.

Needs the robocasa365 env (envs/server/robocasa365_env.sh on the server, envs/local/rc365_env.sh on the Mac).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from affordance_vla.sim import rc365_scan as scan
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_episodes import episode_objects


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def process(env, ds: Path, spec: dict, split: str, task: str, ep: int, out: Path) -> dict:
    meta = json.loads((ds / f"extras/episode_{ep:06d}/ep_meta.json").read_text())
    episode = rc.load_episode(ds, ep, actions=False)  # the scan reads states only
    rc.reset_to_episode(env, episode)
    result = {"task": task, "split": split, "episode": ep, "lang": meta.get("lang"), "events": []}
    if spec["kind"] == "object":
        categories = set(spec["categories"]) if spec.get("categories") else None  # none: any category
        tracked = episode_objects(meta, categories, set(spec["names"]) if spec.get("names") else None)
        result["objects"] = {n: o for n, o in tracked.items()}
        for event in scan.scan_object_grasps(env, episode, {n: o["category"] for n, o in tracked.items()}):
            event["instance"] = tracked[event["object"]]["instance"]
            result["events"].append(event)
        for name, info in tracked.items():
            scan.save_surface(
                out / "surfaces" / f"{info['instance'].replace('/', '__')}.npz", scan.object_surface(env, name)
            )
    else:
        event = scan.scan_part_touch(env, episode, spec.get("joint_suffix"))
        result["events"] = [event] if event else []
    result["steps"] = len(episode["states"])
    return result
