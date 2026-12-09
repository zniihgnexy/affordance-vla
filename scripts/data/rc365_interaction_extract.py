"""Replay the interaction events of RoboCasa365 demonstrations and store the 3D interaction descriptor of each
(AFFO-32): the sphere of surface points around the gripper, the interaction surface, clearance, contacts, and the
motion tracks, at t0-20, -10, 0, +10, +20 steps. The events and their steps come from the extraction of AFFO-15
(`runs/rc365_labels/extract_v1`). One .npz per event under <out>/events/; events already done are skipped, so a run
can be resumed. CPU only. Settings: configs/rc365_interaction/extract.yaml.

  source envs/server/robocasa365_env.sh
  "$RC365_PYTHON" scripts/data/rc365_interaction_extract.py \\
      --config configs/rc365_interaction/extract.yaml [--set workers=6]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

from affordance_vla.config import load_config, resolved
from affordance_vla.plan import rc365_events as ev
from affordance_vla.plan import rc365_interaction_io as io
from affordance_vla.sim import rc365_sphere as sphere
from affordance_vla.sim import robocasa365 as rc

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def target_body(env, event: dict) -> int:
    model = env.sim.model
    root = env.objects[event["object"]].root_body if event["kind"] == "object" else event["part"]
    return model.body_name2id(root)


def event_meta(event: dict, ep_meta: dict, steps: int) -> dict:
    keys = ("task", "split", "episode", "kind", "step", "object", "part", "category", "instance")
    keys += ("hold_steps", "lift_m")
    meta = {k: event[k] for k in keys if k in event}
    return {**meta, "kitchen": io.kitchen_id(ep_meta), "lang": ep_meta.get("lang"), "steps": steps}


def worker(jobs: list[tuple[str, str, list[dict]]], root: str, out: str, seed: int) -> None:
    for split, task, items in jobs:
        ds = rc.dataset_dir(root, task, split)
        env = rc.make_env(ds)
        last_episode, episode = None, None
        for event in items:
            ep = event["episode"]
            target = Path(out) / "events" / f"{io.event_name(split, task, ep, event['_k'])}.npz"
            if target.exists():
                continue
            began = time.time()
            try:
                if ep != last_episode:
                    episode = rc.load_episode(ds, ep)
                    rc.reset_to_episode(env, episode)
                    last_episode = ep
                arrays, info = sphere.replay_event(
                    env, episode, event["step"], target_body(env, event), event["kind"] == "part", seed
                )
                meta = {**event_meta(event, episode["ep_meta"], len(episode["states"])), **info}
                io.save_event(target, arrays, meta)
                print(f"{target.stem}: {time.time() - began:.1f}s", flush=True)
            except Exception:  # recorded, never skipped silently: the summary counts these files
                (Path(out) / "errors").mkdir(exist_ok=True)
                (Path(out) / "errors" / f"{target.stem}.txt").write_text(traceback.format_exc())
                print(f"{target.stem}: FAILED", flush=True)
                last_episode = None
        env.close()


def plan_jobs(events: list[dict], workers: int) -> list[list[tuple[str, str, list]]]:
    """Events dealt to workers by (split, task, episode) so an episode is reset once; each job is one (split, task)."""
    groups: dict[tuple[str, str, int], list[dict]] = {}
    for e in events:
        groups.setdefault((e["split"], e["task"], e["episode"]), []).append(e)
    buckets: list[dict[tuple[str, str], list]] = [{} for _ in range(workers)]
    for k, ((split, task, _), group) in enumerate(sorted(groups.items())):
        for e in group:
            buckets[k % workers].setdefault((split, task), []).append(e)
    return [[(s, t, items) for (s, t), items in b.items()] for b in buckets if b]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config if not Path(args.config).is_absolute() else args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out, root = work / cfg["out"], str(work / cfg["data_root"])
    events = io.select_events(ev.load_results(work / cfg["events"]), cfg["min_lift_m"])
    per_episode: dict[tuple, int] = {}
    for e in events:  # index of the event inside its episode: the file name
        key = (e["split"], e["task"], e["episode"])
        e["_k"] = per_episode.get(key, 0)
        per_episode[key] = e["_k"] + 1
    if cfg.get("limit_per_group"):
        taken: dict[tuple, int] = {}
        kept = []
        for e in events:
            key = (e["split"], e["task"])
            if taken.get(key, 0) < cfg["limit_per_group"]:
                taken[key] = taken.get(key, 0) + 1
                kept.append(e)
        events = kept
    out.mkdir(parents=True, exist_ok=True)
    (out / "extract_config.json").write_text(json.dumps(resolved(cfg, args.config, args.set, REPO), indent=2))
    jobs = plan_jobs(events, min(cfg["workers"], len(events)))
    print(f"{len(events)} events, {len(jobs)} workers -> {out}", flush=True)
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        pool.starmap(worker, [(j, root, str(out), cfg["seed"]) for j in jobs])


if __name__ == "__main__":
    main()
