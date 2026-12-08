"""S1-1: generate dense map labels and true records from RoboCasa365 demonstrations (server, CPU only).

v2 (`all_instances` off): one folder per sample under <out>/samples/: view_<camera>.npz (pixel-resolution maps with the
optional 3D layers), rgb_<camera>.png, truth.json (the true `interaction_record/v1`, base frame, sample meta).
v3 (`all_instances` on): <out>/samples/<name>/<frame>/ for each config frame (`far`, `lead30`), the same files plus
targets.json (every labelled instance of the frame with its record, source demo / template, pixels, visibility); every
labelled instance in view is painted, the maps have the contact-depth layer. Resumable.
Settings: configs/affordance/s1_1_labels_v2.yaml (v2), s1_1_labels_v3.yaml (v3).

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
from affordance_vla.sim.rc365_afford_scene import build_frames, save_frame
from affordance_vla.sim.rc365_afford_templates import load_templates
from affordance_vla.sim.rc365_scan import instance_split

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def sample_name(item: dict) -> str:
    return f"{item['split']}_{item['task']}_{item['episode']:04d}"


def worker(jobs: list[dict], cfg: dict, root: str, out: str) -> None:
    out_dir, envs = Path(out), {}
    all_instances = bool(cfg.get("all_instances"))
    templates = load_templates(REPO / cfg["templates"]) if all_instances else None
    for item in jobs:
        name = sample_name(item)
        target = out_dir / "samples" / name
        done = (
            [target / f["name"] / "targets.json" for f in cfg["frames"]] if all_instances else [target / "truth.json"]
        )
        if all(f.exists() for f in done):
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
            if all_instances:
                samples = build_frames(env, episode, item["event"], item["task"], cfg, meta, templates)
                for sample in samples:
                    save_frame(sample, target / sample["frame"])
            else:
                samples = [build_sample(env, episode, item["event"], item["task"], cfg, meta)]
                save_sample(samples[0], target)
            print(
                f"{name}: {samples[0]['info']['kind']} "
                + " ".join(
                    f"{s['frame']}: {len(s.get('targets', [0]))} targets visible {s['info']['contact_visible']}"
                    for s in samples
                )
                + f" {time.time() - began:.0f}s",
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
    ap.add_argument(
        "--only", nargs="*", default=None, metavar="NAME", help="only these samples, e.g. pretrain_OpenDrawer_0001"
    )
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    root, out = work / cfg["data_root"], work / cfg["out"]
    s = cfg["sampling"]
    items = select_parts(work / cfg["events"]["parts"], root, cfg["parts"], s["splits"], s["part_per_task_split"])
    items += select_objects(
        work / cfg["events"]["objects"], root, s["splits"], s["object_per_category_split"], cfg["min_lift_m"]
    )
    if args.only is not None:
        items = [i for i in items if sample_name(i) in set(args.only)]
    print(
        f"{len(items)} samples ({sum('instance' in i for i in items)} objects), {cfg['workers']} workers -> {out}",
        flush=True,
    )
    if args.dry_run:
        return
    (out / "samples").mkdir(parents=True, exist_ok=True)
    if cfg.get("all_instances"):  # the templates the run used, next to the run
        (out / "instance_templates.json").write_text((REPO / cfg["templates"]).read_text())
    (out / "gen_config.json").write_text(json.dumps(resolved(cfg, args.config, args.set, REPO), indent=2))
    (out / "selection.json").write_text(
        json.dumps([{k: v for k, v in i.items() if k != "event"} for i in items], indent=1)
    )
    jobs = deal(items, min(cfg["workers"], len(items)))
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        pool.starmap(worker, [(j, cfg, str(root), str(out)) for j in jobs])


if __name__ == "__main__":
    main()
