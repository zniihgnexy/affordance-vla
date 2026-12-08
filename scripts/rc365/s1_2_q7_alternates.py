"""AFFO-53 Q7, stage 1 (CPU simulator): choose the snapshots and find another real target in each snapshot's scene.

For each task: labelled human demonstrations are drawn in random order (seeded); each is replayed to its first state
with the simulator (as `rc365_extract.py` does); every other handle / knob / drawer / door of the fixture (part tasks),
or every other object of a category with grasp statistics (pick tasks), is turned into a contact in the base frame by
the evaluation's own `PlanOracle` formulas. The nearest one that is 8-30 cm from the demonstrated contact, visible in
one of the two agent-view cameras and inside the demonstrated workspace becomes the *real alternative*. Episodes
without one are skipped (counted in `rejected`). Writes `<out>/alternates_<task>.json`.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s1_2_q7_alternates.py --config configs/s1_2/q7.yaml
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.q7_snapshots import pick_alternate, usable_steps, workspace_box  # noqa: E402
from affordance_vla.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
IMAGE = 224
SLIDE = 2  # mjtJoint code of a slide joint (a drawer)


def read_state(root: Path, task: str, episode: int, split: str = "pretrain") -> np.ndarray:
    """(T, 16) observation.state of a human episode of `split` (base pose 0:7, gripper relative to the base 7:10)."""
    from affordance_vla.sim import robocasa365 as rc

    path = rc.dataset_dir(root, task, split) / f"data/chunk-000/episode_{episode:06d}.parquet"
    return np.stack(pd.read_parquet(path, columns=["observation.state"])["observation.state"].values)


def part_contacts(oracle, task: str, obs: dict) -> list[dict]:
    """One contact per joint of the task's handles or knobs, from the oracle's formulas: every door of the cabinet
    fixture, every knob of the stove, and (drawers) every drawer handle of the whole scene (slide joints)."""
    from affordance_vla.sim import rc365_scan as scan

    env, model = oracle.env, oracle.model
    prefix = {"TurnOffStove": lambda: env.stove.naming_prefix, "OpenDrawer": lambda: "",
              "OpenCabinet": lambda: env.fxtr.name}[task]()
    first: dict[int, int] = {}
    for body in oracle._bodies(prefix):
        joint = scan._joint_above(model, body)
        if joint is not None and (task != "OpenDrawer" or int(model.jnt_type[joint]) == SLIDE):
            first.setdefault(joint, body)
    out = []
    for joint, body in sorted(first.items()):
        oracle.candidates, oracle.index = [(body, joint)], 0
        event = oracle._event(obs)
        out.append({"name": model.body_id2name(body), "contact": event.contact, "category": None, "fallback": False})
    return out


def object_contacts(oracle, stats: dict, obs: dict) -> list[dict]:
    """The other objects of the scene: object pose plus the category's grasp offset, or the object's centre (flagged
    `fallback`) when the category has no grasp statistics in this task."""
    from affordance_vla.sim.rc365_episodes import episode_objects

    env, model, data = oracle.env, oracle.model, oracle.data
    found = episode_objects(env.get_ep_meta(), None, None)
    base_pos, to_base = oracle._frame(obs)[0], oracle._frame(obs)[1].T
    out = []
    for name, info in found.items():
        if name in ("obj", "container") or name not in env.objects:  # the object and its goal are not alternatives
            continue
        category = info["category"]
        known = category in stats["categories"]
        offset = np.array(stats["categories"][category]["offset"]) if known else np.zeros(3)
        body = model.body_name2id(env.objects[name].root_body)
        world = data.xpos[body] + data.xmat[body].reshape(3, 3) @ offset
        out.append({"name": name, "contact": to_base @ (world - base_pos), "category": category,
                    "fallback": not known})
    return out


def flags(contact: np.ndarray, cameras: dict, box: tuple[np.ndarray, np.ndarray]) -> dict:
    from affordance_vla.sim.rc365_plan_draw import DRAWN_CAMERAS, project

    seen = False
    for name in DRAWN_CAMERAS:
        u, v = project(cameras[name], contact[None], IMAGE)[0]
        seen = seen or (np.isfinite(u) and 4 <= u < IMAGE - 4 and 4 <= v < IMAGE - 4)
    return {"visible": bool(seen), "inside": bool((contact >= box[0]).all() and (contact <= box[1]).all())}


def worker(task: str, cfg: dict, out: str) -> None:
    from affordance_vla.sim import robocasa365 as rc
    from affordance_vla.sim.rc365_plan_draw import load_cameras
    from affordance_vla.sim.rc365_plan_oracle import PlanOracle
    from affordance_vla.training.rc365_plan_data import PlanTable

    started = time.time()
    stats = json.loads((W / cfg["stats"]).read_text())
    table = PlanTable(W / cfg["plan_table"], [task])
    box = workspace_box([table.episodes[(task, e)].rel for e in table.by_task[task]], cfg["box_margin_m"])
    cameras, root = load_cameras(), W / cfg["data_root"]
    split = cfg.get("split", "pretrain")  # AFFO-55: "target" = the held-out demonstrations
    ds = rc.dataset_dir(root, task, split)
    env = rc.make_env(ds)
    order = np.random.default_rng([cfg["seed"], sum(map(ord, task))]).permutation(table.by_task[task])
    kept, rejected = [], {"no_steps": 0, "no_candidate": 0, "no_valid_alternate": 0, "error": 0}
    try:
        for episode in order[: cfg["max_tries_per_task"]]:
            if len(kept) >= cfg["episodes_per_task"]:
                break
            plan = table.episodes[(task, int(episode))]
            steps = usable_steps(plan, cfg["step_fractions"], cfg["min_remaining_m"])
            if not steps:
                rejected["no_steps"] += 1
                continue
            try:
                state = read_state(root, task, int(episode), split)
                rc.reset_to_episode(env, rc.load_episode(ds, int(episode)))
                obs = {"state.base_position": state[0, 0:3], "state.base_rotation": state[0, 3:7],
                       "state.end_effector_position_relative": state[0, 7:10]}
                oracle = PlanOracle(stats, task, "true")
                oracle.reset(env, 0, obs)
                found = (part_contacts(oracle, task, obs) if oracle.is_part
                         else object_contacts(oracle, stats[task], obs))
            except Exception as error:  # a replay that fails is counted, never skipped silently
                rejected["error"] += 1
                print(f"{task} {episode}: {error!r}", flush=True)
                continue
            if not found:
                rejected["no_candidate"] += 1
                continue
            for candidate in found:
                candidate["contact"] = np.asarray(candidate["contact"], dtype=float)
                candidate.update(flags(candidate["contact"], cameras, box))
            chosen = pick_alternate(plan.event.contact, found, cfg["alt_min_m"], cfg["alt_max_m"])
            print(f"{task} episode {episode}: {len(found)} candidates, "
                  f"{'alternate ' + chosen['name'] if chosen else 'no valid alternate'}", flush=True)
            if chosen is None:
                rejected["no_valid_alternate"] += 1
                continue
            kept.append({"task": task, "episode": int(episode), "steps": steps,
                         "true_contact": plan.event.contact.tolist(),
                         "alternate": {**{k: v for k, v in chosen.items() if k != "contact"},
                                       "contact": chosen["contact"].tolist()},
                         "n_candidates": len(found)})
    finally:
        env.close()
    (Path(out) / f"alternates_{task}.json").write_text(json.dumps(
        {"task": task, "snapshots": kept, "rejected": rejected,
         "tried": int(min(len(order), cfg["max_tries_per_task"])),
         "seconds": round(time.time() - started)}, indent=1))
    print(f"{task}: {len(kept)} episodes kept, rejected {rejected}, {time.time() - started:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)["snapshots"]
    out = W / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in cfg["tasks"] if not (out / f"alternates_{t}.json").exists()]
    with mp.get_context("spawn").Pool(min(cfg["workers"], max(len(tasks), 1))) as pool:
        pool.starmap(worker, [(t, cfg, str(out)) for t in tasks])


if __name__ == "__main__":
    main()
