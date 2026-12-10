"""S5-3 step 1 (CPU, <= 8 simulator processes): the training frames of the point head.

For every training / validation demonstration (the S3-2 split: S2-1's seen kitchens and instances with `train` / `val`
parts, except the tasks M and D, which come from S4-1's category-level labels as in K-Pred) replay the demonstration to
`frames.per_demo` evenly spaced steps over 0 .. event step plus its main frame (S2-1's far30 / S4-1's far) and write
`<out>/frames/<sample>/s<step>.npz` (`affordance_vla/sim/s5_3_frames.py`). Also writes `<out>/demos.json`.
Resumable; a failed demonstration leaves `<out>/errors/<sample>.txt`.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD:$PWD/scripts/affordance
  "$RC365_PYTHON" scripts/affordance/s5_3_render_frames.py --config configs/affordance/s5_3_point.yaml [--only NAME ...]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import traceback
import zlib
from pathlib import Path

from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]


def part_of(name: str, parts: dict) -> str:
    h = zlib.crc32(name.encode()) % 100
    return "train" if h < parts["train"] else "val" if h < parts["train"] + parts["val"] else "seen_test"


def demo_list(cfg: dict, work: Path) -> list[dict]:
    """Training and validation demonstrations with their event, kind of label and main step."""
    import s4_1_gen_labels as g41

    from affordance_vla.sim.rc365_afford_sampling import select_objects, select_parts

    s21 = load_config(REPO / "configs/affordance/s2_1_labels_v1.yaml")
    frames = json.loads((work / cfg["cache_s2_1"] / "frames.json").read_text())
    wanted = {
        f["sample"] for f in frames if f["frame"] == "far30" and f["split"] == "seen" and f["part"] in ("train", "val")
    }
    root, s = work / s21["data_root"], s21["sampling"]
    items = select_parts(work / s21["events"]["parts"], root, s21["parts"], s["splits"], s["part_per_task_split"])
    items += select_objects(
        work / s21["events"]["objects"], root, s["splits"], s["object_per_category_split"], s21["min_lift_m"]
    )
    out = []
    for it in items:
        name = f"{it['split']}_{it['task']}_{it['episode']:04d}"
        if name in wanted and it["task"] not in ("CoffeeSetupMug", "OpenDrawer"):
            info = json.loads((work / cfg["labels_s2_1"] / "samples" / name / "far30" / "targets.json").read_text())[
                "frame"
            ]
            out.append(
                {
                    "name": name,
                    **{k: it[k] for k in ("task", "split", "episode", "event")},
                    "label": "demo",
                    "main_step": info["frame_step"],
                }
            )
    c41 = load_config(REPO / cfg["category"])
    for job in g41.collect_jobs(c41, work):
        name = f"pretrain_{job['task']}_{job['episode']:04d}"
        part = part_of(name, cfg["seen_parts"])
        if part in ("train", "val"):
            info = json.loads(
                (
                    work
                    / c41["out"]
                    / "labels"
                    / job["task"]
                    / f"episode_{job['episode']:06d}"
                    / "far"
                    / "targets.json"
                ).read_text()
            )["frame"]
            out.append(
                {
                    "name": name,
                    "task": job["task"],
                    "split": "pretrain",
                    "episode": job["episode"],
                    "event": job["event"],
                    "label": "category",
                    "main_step": info["frame_step"],
                }
            )
    for d in out:
        d["part"] = (
            part_of(d["name"], cfg["seen_parts"])
            if d["label"] == "category"
            else next(f["part"] for f in frames if f["sample"] == d["name"] and f["frame"] == "far30")
        )
    return sorted(out, key=lambda d: (d["task"], d["episode"]))


def worker(jobs: list[dict], cfg: dict, work: str, wid: int) -> None:
    from affordance_vla.affordance import category as cat
    from affordance_vla.sim import robocasa365 as rc
    from affordance_vla.sim import s5_3_frames as fr
    from affordance_vla.sim.rc365_afford_templates import load_templates

    work_p = Path(work)
    out = work_p / cfg["out"]
    fcfg = {**load_config(REPO / "configs/affordance/s2_1_labels_v1.yaml"), **cfg["frames"]}
    c41 = load_config(REPO / cfg["category"])
    models = {k: cat.load_model(work_p / c41["out"] / "model" / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    templates = load_templates(REPO / fcfg["templates"])
    envs: dict = {}
    for d in jobs:
        target = out / "frames" / d["name"]
        steps = fr.pre_contact_steps(d["event"]["step"], cfg["frames"]["per_demo"], (d["main_step"],))
        if all((target / f"s{s:04d}.npz").exists() for s in steps):
            continue
        try:
            ds = rc.dataset_dir(work_p / fcfg["data_root"], d["task"], d["split"])
            env = envs.get((d["split"], d["task"]))
            if env is None:
                for old in envs.values():
                    old.close()
                envs.clear()
                env = envs[(d["split"], d["task"])] = rc.make_env(ds)
            episode = rc.load_episode(ds, d["episode"], actions=False)
            meta = {
                "sample": d["name"],
                "task": d["task"],
                "lang": episode["ep_meta"].get("lang"),
                "layout_id": episode["ep_meta"].get("layout_id"),
                "label": d["label"],
                "part": d["part"],
                "main_step": d["main_step"],
                "event_step": d["event"]["step"],
            }
            fcfg_d = {**fcfg, "surface_points": cfg["frames"]["surface_points"]}
            samples = fr.export_steps(env, episode, d["event"], d["task"], fcfg_d, meta, templates, steps, models)
            target.mkdir(parents=True, exist_ok=True)
            for s, smp in zip(steps, samples):
                fr.save_frame(smp, target / f"s{s:04d}.npz")
            print(f"{d['name']} {len(steps)} frames", flush=True)
        except Exception:
            (out / "errors").mkdir(parents=True, exist_ok=True)
            (out / "errors" / f"{d['name']}.txt").write_text(traceback.format_exc())
            print(f"{d['name']} FAILED", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    demos = demo_list(cfg, work)
    if args.only:
        demos = [d for d in demos if d["name"] in set(args.only)]
    (work / cfg["out"]).mkdir(parents=True, exist_ok=True)
    (work / cfg["out"] / "demos.json").write_text(json.dumps(demos, indent=1, default=float))
    by = {}
    for d in demos:
        by[(d["label"], d["part"])] = by.get((d["label"], d["part"]), 0) + 1
    print(len(demos), "demonstrations", by, flush=True)
    if args.dry_run:
        return
    n = min(cfg["frames"]["workers"], len(demos))
    chunks = [demos[k::n] for k in range(n)]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(c, cfg, str(work), i)) for i, c in enumerate(chunks)]
    [p.start() for p in procs]
    [p.join() for p in procs]


if __name__ == "__main__":
    main()
