"""S4-1: category-level labels for every pretrain human demonstration of the two platforms (server, CPU only, <=
12 processes).

Per demonstration: `<out>/labels/<task>/episode_XXXXXX/` holds, for the frames `far` and `lead30`, the same files as the
S1-1 labels (view_*.npz maps, rgb_*.png, truth.json = `interaction_record/v1` of the demonstrated instance,
targets.json =
every category-labelled instance in view) with source `category:<kind>`; and `category_event.npz`: the label in
the instance's
body frame, and for EVERY step of the episode the label in the robot base frame of that step (coverage), plus the event
fields in the layout of the per-demonstration plan table (`kind, contact, approach, closing, motion, turn,
event_step, rel,
gripper`; the plan vectors themselves are built by stage 5). Resumable. Writes `coverage.json`.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_gen_labels.py --config configs/affordance/s4_1_category.yaml
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config, resolved
from affordance_vla.sim import rc365_category as rcat
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_templates import load_templates
from affordance_vla.sim.rc365_cf import pick_event

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
KIND_OF_TASK = {"CoffeeSetupMug": "mug_handle", "OpenDrawer": "drawer_handle"}


def labels_dir(split: str) -> str:
    return "labels" if split == "pretrain" else f"labels_{split}"


def process(job: dict, cfg: dict, work: Path, out: Path, models: dict, templates: dict, envs: dict) -> dict:
    task, ep, split = job["task"], job["episode"], job["split"]
    target_dir = out / labels_dir(split) / task / f"episode_{ep:06d}"
    if (target_dir / "category_event.npz").exists():
        return {"skipped": True}
    ds = rc.dataset_dir(work / cfg["data_root"], task, split)
    env = envs.get(task)
    if env is None:
        env = envs[task] = rc.make_env(ds)
    episode = rc.load_episode(ds, ep, actions=True)
    rc.reset_to_episode(env, episode)
    meta = {
        "sample": f"{split}_{task}_{ep:04d}",
        "task": task,
        "episode": ep,
        "seed": cfg["seed"],
        "bundle_split": split,
        "lang": episode["ep_meta"].get("lang"),
        "asset": job["instance"],
    }
    rel = data.read_state(work, task, split, ep)[:, 7:10]
    return rcat.label_episode(
        env, episode, job["event"], task, cfg, models, templates, meta, target_dir, rel, episode["actions"][:, 6]
    )  # actions: env layout, eef pos 0:3, rot 3:6, gripper 6, base 7:10, torso 10, mode 11


def worker(jobs: list[dict], cfg: dict, work: str, out: str, wid: int, split: str) -> None:
    work_p, out_p = Path(work), Path(out)
    models = {k: cat.load_model(out_p / "model" / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    templates = load_templates(REPO / cfg["templates"])
    envs, rows = {}, []
    for job in jobs:
        t0 = time.time()
        try:
            row = process(job, cfg, work_p, out_p, models, templates, envs)
            row |= {
                "task": job["task"],
                "episode": job["episode"],
                "asset": job["instance"],
                "seconds": time.time() - t0,
            }
            print(f"{job['task']} {job['episode']:04d} ok {row.get('seconds', 0):.0f}s", flush=True)
        except Exception:
            (out_p / "errors").mkdir(exist_ok=True)
            (out_p / "errors" / f"{job['task']}_{job['episode']:04d}.txt").write_text(traceback.format_exc())
            row = {"task": job["task"], "episode": job["episode"], "failed": True}
            print(f"{job['task']} {job['episode']:04d} FAILED", flush=True)
        rows.append(row)
    (out_p / "logs").mkdir(exist_ok=True)
    (out_p / "logs" / f"gen_rows_{rows_prefix(split)}{wid}.json").write_text(json.dumps(rows, default=float))


def rows_prefix(split: str) -> str:
    return "" if split == "pretrain" else f"{split}_"


def collect_jobs(cfg: dict, work: Path, split: str = "pretrain") -> list[dict]:
    """One job per demonstration with an event, in episode order; `instance`: the mug asset or the handle model."""
    jobs = []
    for task in KIND_OF_TASK:
        extract = work / cfg["extract"]
        models = {}
        if task == "OpenDrawer":
            models = data.handle_models(rc.dataset_dir(work / cfg["data_root"], task, split), extract, split, task)
        for p in sorted((extract / "episodes").glob(f"{split}_{task}_*.json")):
            r = json.loads(p.read_text())
            e = pick_event(r, task)
            if e is None:
                continue
            name = models.get(r["episode"], "?") if task == "OpenDrawer" else r["objects"][e["object"]]["instance"]
            jobs.append(
                {
                    "task": task,
                    "episode": r["episode"],
                    "event": e,
                    "steps": r["steps"],
                    "split": split,
                    "instance": name,
                }
            )
    return jobs


def per_instance(jobs: list[dict], n: int) -> tuple[list[dict], dict]:
    """The first `n` demonstrations (episode order) of every instance, and the table of all of them (drawn or not)."""
    seen: dict[str, list[dict]] = {}
    for j in jobs:
        seen.setdefault(f"{j['task']}/{j['instance']}", []).append(j)
    table = {
        k: {"episodes": [j["episode"] for j in v], "drawn": [j["episode"] for j in v[:n]]} for k, v in seen.items()
    }
    return [j for v in seen.values() for j in v[:n]], table


def coverage(cfg: dict, work: Path, out: Path, split: str = "pretrain") -> dict:
    """Per task: demonstrations, labelled demonstrations, labelled steps / steps, label-to-demo distances."""
    pattern = f"gen_rows_{rows_prefix(split)}[0-9]*.json"
    rows = [r for p in sorted((out / "logs").glob(pattern)) for r in json.loads(p.read_text())]
    res = {}
    for task in KIND_OF_TASK:
        allj = [j for j in collect_jobs(cfg, work, split) if j["task"] == task]
        total = json.loads((rc.dataset_dir(work / cfg["data_root"], task, split) / "meta/info.json").read_text())[
            "total_episodes"
        ]
        files = sorted((out / labels_dir(split) / task).glob("episode_*/category_event.npz"))
        steps, labelled, dist, widths = 0, 0, [], []
        for f in files:
            z = np.load(f)
            ok = np.isfinite(z["centre_per_step"]).all(axis=1)
            steps += int(z["steps"])
            labelled += int(ok.sum())
            dist.append(float(np.linalg.norm(z["body_point"] - z["demo_contact_body"]) * 100))
            widths.append(float(z["hold_width"]))
        res[task] = {
            "demos_in_bundle": total,
            "demos_with_event": len(allj),
            "demos_without_event": total - len(allj),
            "demos_labelled": len(files),
            "steps": steps,
            "steps_labelled": labelled,
            "step_coverage": labelled / steps if steps else 0.0,
            "label_to_demo_contact_cm_median": float(np.median(dist)) if dist else None,
            "hold_width_median_m": float(np.median(widths)) if widths else None,
            "failed": sum(1 for r in rows if r.get("failed") and r["task"] == task),
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--split", default="pretrain", choices=("pretrain", "target"))
    ap.add_argument("--per-instance", type=int, default=None, help="only the first N demonstrations of each instance")
    ap.add_argument("--only", nargs="*", default=None, help="TASK:EPISODE, e.g. OpenDrawer:3")
    ap.add_argument("--summary", action="store_true", help="only write the coverage file from what exists")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    cover = out / ("coverage.json" if args.split == "pretrain" else f"coverage_{args.split}.json")
    if args.summary:
        cover.write_text(json.dumps(coverage(cfg, work, out, args.split), indent=1))
        print(cover.read_text())
        return
    jobs = collect_jobs(cfg, work, args.split)
    if args.only:
        want = {tuple(x.split(":")) for x in args.only}
        jobs = [j for j in jobs if (j["task"], str(j["episode"])) in want]
    if args.per_instance:
        jobs, table = per_instance(jobs, args.per_instance)
        (out / labels_dir(args.split)).mkdir(parents=True, exist_ok=True)
        (out / labels_dir(args.split) / "selection.json").write_text(json.dumps(table, indent=1))
    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (out / labels_dir(args.split)).mkdir(parents=True, exist_ok=True)
    (out / labels_dir(args.split) / "gen_config.json").write_text(
        json.dumps(resolved(cfg, args.config, args.set, REPO) | {"commit": commit}, indent=2)
    )
    n = min(cfg["workers"], len(jobs))
    chunks = [jobs[k::n] for k in range(n)]
    print(f"{len(jobs)} demonstrations ({args.split}), {n} workers -> {out}", flush=True)
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=worker, args=(c, cfg, str(work), str(out), i, args.split)) for i, c in enumerate(chunks)
    ]
    [p.start() for p in procs]
    [p.join() for p in procs]
    cover.write_text(json.dumps(coverage(cfg, work, out, args.split), indent=1))
    print(cover.read_text())


if __name__ == "__main__":
    main()
