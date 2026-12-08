"""S1-1: generate dense map labels and true records from RoboCasa365 demonstrations (server, CPU only).

One folder per sample under <out>/samples/: view_<camera>.npz (pixel-resolution maps with the optional 3D layers),
rgb_<camera>.png, truth.json (the true `interaction_record/v1`, base frame, with the sample's meta). Resumable.
Settings: configs/affordance/s1_1_labels_v2.yaml.

  source envs/server/project_env.sh rc365
  "$RC365_PYTHON" scripts/affordance/gen_labels.py --config configs/affordance/s1_1_labels_v2.yaml [--set workers=4]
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
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_labels import build_sample, save_sample
from affordance_vla.sim.rc365_afford_sampling import select_objects, select_parts
from affordance_vla.sim.rc365_scan import instance_split

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def sample_name(item: dict) -> str:
    return f"{item['split']}_{item['task']}_{item['episode']:04d}"


def worker(jobs: list[dict], cfg: dict, root: str, out: str) -> None:
    out_dir, envs = Path(out), {}
    for item in jobs:
        name = sample_name(item)
        target = out_dir / "samples" / name
        if (target / "truth.json").exists():
            continue
        began = time.time()
        try:
            ds = rc.dataset_dir(root, item["task"], item["split"])
            env = envs.get((item["split"], item["task"]))
            if env is None:
                for old in envs.values():
                    old.close()
                envs.clear()
                env = envs[(item["split"], item["task"])] = rc.make_env(ds)
            episode = rc.load_episode(ds, item["episode"], actions=False)
            rc.reset_to_episode(env, episode)
            meta = {
                "sample": name,
                "task": item["task"],
                "bundle_split": item["split"],
                "episode": item["episode"],
                "layout_id": item["layout_id"],
                "style_id": episode["ep_meta"].get("style_id"),
                "lang": episode["ep_meta"].get("lang"),
                "seed": cfg["seed"],
            }
            if "instance" in item:
                meta |= {
                    "instance": item["instance"],
                    "instance_split": instance_split(item["instance"], item["category"]),
                }
            sample = build_sample(env, episode, item["event"], item["task"], cfg, meta)
            save_sample(sample, target)
            print(
                f"{name}: {sample['info']['kind']} visible {sample['info']['contact_visible']} "
                f"{time.time() - began:.0f}s",
                flush=True,
            )
        except Exception:  # recorded, never skipped silently: the summary counts these files
            (out_dir / "errors").mkdir(exist_ok=True)
            (out_dir / "errors" / f"{name}.txt").write_text(traceback.format_exc())
            print(f"{name}: FAILED", flush=True)


def deal(items: list[dict], workers: int) -> list[list[dict]]:
    """Samples dealt to workers, grouped by (split, task) so a worker rebuilds few environments."""
    items = sorted(items, key=lambda i: (i["split"], i["task"], i["episode"]))
    chunk = -(-len(items) // workers)
    return [items[k : k + chunk] for k in range(0, len(items), chunk)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true", help="list the selection and stop")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    root, out = work / cfg["data_root"], work / cfg["out"]
    s = cfg["sampling"]
    items = select_parts(work / cfg["events"]["parts"], root, cfg["parts"], s["splits"], s["part_per_task_split"])
    items += select_objects(
        work / cfg["events"]["objects"], root, s["splits"], s["object_per_category_split"], cfg["min_lift_m"]
    )
    print(
        f"{len(items)} samples ({sum('instance' in i for i in items)} objects), {cfg['workers']} workers -> {out}",
        flush=True,
    )
    if args.dry_run:
        return
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "gen_config.json").write_text(json.dumps(resolved(cfg, args.config, args.set, REPO), indent=2))
    (out / "selection.json").write_text(
        json.dumps([{k: v for k, v in i.items() if k != "event"} for i in items], indent=1)
    )
    jobs = deal(items, min(cfg["workers"], len(items)))
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        pool.starmap(worker, [(j, cfg, str(root), str(out)) for j in jobs])


if __name__ == "__main__":
    main()
