"""S7-2: demonstrations of the same contact point taken from different directions (server, CPU only, <= 12 processes).

Per source demonstration (human, pretrain, a lifted mug grasp) and direction variant (the demonstrated grasp turned
about the mug's vertical axis, `yaw:30`, or about the hand's approach axis, `roll:-45`, through the grasp centre; the
contact point is unchanged) the arm goes to the grasp on a
scripted path and the demonstration's carry is replayed object-centrically (`rc365_dir.run_direction`). A success of the
environment's own task check is kept: replayed again from the written actions, rendered, labelled at category level with
the plan direction of the commanded grasp (`direction_plan`) and written under
`<out>/counterfactual/samples/CoffeeSetupMug/<sample>/` (the layout of S4-1, so its replay and bundle tools read it).
Every attempt is logged in `<out>/counterfactual/attempts/episode_XXXXXX.json`; failed ones also keep their actions.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s7_2_gen_directions.py --config configs/affordance/s7_2_directions.yaml
  ... --set out=runs/rc365_category/s7_2_pilot_a --only 14 18     # a pilot: another folder, a few demonstrations
  ... --summary                                                    # counts from the attempt files
  ... --assemble                                                   # the kept samples as one LeRobot bundle
  ... --replan                                                     # plan = the commanded direction (finished samples)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s4_1_gen_counterfactual import keep_sample, load_sample  # noqa: E402  (same folder)

from affordance_vla.affordance import category as cat  # noqa: E402
from affordance_vla.affordance.direction_plan import (  # noqa: E402
    COMMANDED_SOURCE,
    check_commanded_plans,
    plan_from_commanded,
)
from affordance_vla.config import load_config, resolved  # noqa: E402
from affordance_vla.sim import rc365_cf as sim  # noqa: E402
from affordance_vla.sim import rc365_cf_data as cfdata  # noqa: E402
from affordance_vla.sim import rc365_cf_sample as cs  # noqa: E402
from affordance_vla.sim import rc365_dir as rdir  # noqa: E402
from affordance_vla.sim import robocasa365 as rc  # noqa: E402
from affordance_vla.sim.rc365_afford_templates import load_templates  # noqa: E402
from affordance_vla.sim.rc365_category_data import quat_to_mat  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
BUNDLE = "lerobot_dir"


def sample_id(task: str, ep: int, variant: str) -> str:
    kind, deg = rdir.parse_variant(variant)
    return f"cf_{task}_{ep:04d}_{kind}_deg_{deg:+.0f}"


def collect_jobs(cfg: dict, work: Path) -> list[dict]:
    d = cfg["directions"]
    jobs = []
    for p in sorted((work / cfg["extract"] / "episodes").glob(f"{d['source_split']}_{d['task']}_*.json")):
        r = json.loads(p.read_text())
        event = sim.pick_event(r, d["task"])
        if event is not None:
            jobs.append({"episode": int(r["episode"]), "event": event})
    return jobs


def finish_sample(sdir: Path, row: dict) -> None:
    """The plan of a kept sample carries the commanded grasp's direction; the record gets the plan-label check."""
    path = sdir / "labels_moved" / "category_event.npz"
    with np.load(path) as z, np.load(sdir / "sample.npz") as s:
        label = {k: z[k] for k in z.files}
        base_rot = quat_to_mat(s["state"][int(z["event_step"]), 3:7])
    plan = plan_from_commanded(label, base_rot, row["plan_world"]["closing"], row["plan_world"]["approach"])
    np.savez_compressed(path, **plan)
    row["plan_label"] = {k: np.asarray(label[k]).tolist() for k in ("demo_closing_base", "demo_approach_base")}
    row["plan_source"] = COMMANDED_SOURCE
    (sdir / "record.json").write_text(json.dumps(row, indent=1, default=float))


def replan(out: Path) -> dict:
    """Rewrite the plan of every kept sample from its commanded direction (the first batch took the event-hand one)."""
    done = 0
    for r in all_rows(out):
        if not r.get("kept"):
            continue
        sdir = out / "counterfactual/samples" / r["task"] / r["sample"]
        rec = json.loads((sdir / "record.json").read_text())
        if rec.get("plan_source") == COMMANDED_SOURCE:
            continue
        finish_sample(sdir, rec)
        done += 1
    return {"replanned": done}


def process(job: dict, cfg: dict, work: Path, out: Path, models: dict, templates: dict, envs: dict) -> list[dict]:
    d, ep = cfg["directions"], job["episode"]
    log = out / "counterfactual/attempts" / f"episode_{ep:06d}.json"
    if log.exists():
        return json.loads(log.read_text())
    ds = rc.dataset_dir(work / cfg["data_root"], d["task"], d["source_split"])
    env = envs.get("env") or envs.setdefault("env", rc.make_env(ds))
    src = cs.load_source(env, ds, d["task"], ep, job["event"])
    p = {**d["grasp"], **d["outcome"]}
    label_cfg = {**cfg, "exact_contact": True}
    rows = []
    for variant in d["variants"]:
        t0, sid = time.time(), sample_id(d["task"], ep, variant)
        row = {"sample": sid, "task": d["task"], "source_episode": ep, "variant": variant, "kept": False}
        row["seed"] = int(cfg["seed"]) * 100000 + ep
        try:
            res, new, roll = rdir.run_direction(env, src, variant, p)
            row |= res
            if not res["success"]:
                failed = out / "counterfactual/failed" / d["task"] / f"{sid}.npz"
                failed.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(failed, actions=np.asarray(roll.actions), states=np.asarray(roll.states))
            else:
                sdir = out / "counterfactual/samples" / d["task"] / sid
                row = keep_sample(env, src, new, roll, row, label_cfg, models, templates, sdir, "labels_moved")
                if row.get("kept"):
                    finish_sample(sdir, row)
                else:
                    row["reason"] = "replay_failed"
        except Exception:
            row |= {"success": False, "reason": "error", "error": " | ".join(traceback.format_exc().splitlines()[-3:])}
            envs.pop("env", None)  # a scene error may leave the environment unusable: build a new one
        row["seconds"] = time.time() - t0
        rows.append(row)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(rows, indent=1, default=float))
    return rows


def worker(jobs: list[dict], cfg: dict, work: str, out: str) -> None:
    work_p, out_p = Path(work), Path(out)
    models_dir = work_p / cfg["models_from"] / "model"
    models = {k: cat.load_model(models_dir / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    templates = load_templates(REPO / cfg["templates"])
    envs: dict = {}
    for job in jobs:
        try:
            rows = process(job, cfg, work_p, out_p, models, templates, envs)
            print(f"{job['episode']:04d} kept {sum(1 for r in rows if r.get('kept'))}/{len(rows)}", flush=True)
        except Exception:
            (out_p / "errors").mkdir(exist_ok=True)
            (out_p / "errors" / f"dir_{job['episode']:04d}.txt").write_text(traceback.format_exc())
            print(f"{job['episode']:04d} FAILED", flush=True)


def all_rows(out: Path) -> list[dict]:
    return [r for p in sorted((out / "counterfactual/attempts").glob("*.json")) for r in json.loads(p.read_text())]


def summary(out: Path) -> dict:
    """Counts from the attempt files: per direction variant tried / kept and the failure reasons."""
    by: dict = {}
    for r in all_rows(out):
        d = by.setdefault(r["variant"], {"tried": 0, "kept": 0, "reasons": {}})
        d["tried"] += 1
        d["kept"] += int(bool(r.get("kept")))
        d["reasons"][r["reason"]] = d["reasons"].get(r["reason"], 0) + 1
    tried, kept = sum(v["tried"] for v in by.values()), sum(v["kept"] for v in by.values())
    return {"attempts": tried, "kept": kept, "by_variant": by}


def assemble(cfg: dict, work: Path, out: Path) -> dict:
    task = cfg["directions"]["task"]
    base = rc.dataset_dir(work / cfg["data_root"], task, cfg["directions"]["source_split"])
    root = out / "counterfactual/samples" / task
    # Only the kept attempts: a worker that failed midway (reason `error`) can leave a half-written folder behind.
    dirs = sorted(root / r["sample"] for r in all_rows(out) if r.get("kept"))
    missing = [d.name for d in dirs if not (d / "record.json").exists()]
    if missing:
        raise RuntimeError(f"kept samples without a record: {missing[:5]}")
    check_commanded_plans(d / "labels_moved/category_event.npz" for d in dirs)
    samples = [load_sample(base, d) for d in dirs]
    return {task: cfdata.write_bundle(out / "counterfactual" / BUNDLE / task / "lerobot", task, samples, base)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--only", nargs="*", type=int, default=None, help="source episodes, e.g. 14 18")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--replan", action="store_true", help="plan = the commanded direction, for finished samples")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    if args.replan:
        print(json.dumps(replan(out)))
        return
    if args.summary or args.assemble:
        res = assemble(cfg, work, out) if args.assemble else summary(out)
        name = "assembled.json" if args.assemble else "summary.json"
        (out / "counterfactual" / name).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    jobs = collect_jobs(cfg, work)
    if args.only:
        jobs = [j for j in jobs if j["episode"] in set(args.only)]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = head.stdout.strip()
    (out / "counterfactual").mkdir(parents=True, exist_ok=True)
    conf = out / "counterfactual/gen_config.json"
    if not conf.exists():
        conf.write_text(json.dumps(resolved(cfg, args.config, args.set, REPO) | {"commit": commit}, indent=2))
    n = max(1, min(cfg["directions"]["workers"], len(jobs)))
    print(f"{len(jobs)} source demonstrations, {n} workers -> {out}/counterfactual", flush=True)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(jobs[i::n], cfg, str(work), str(out))) for i in range(n)]
    [p.start() for p in procs]
    [p.join() for p in procs]
    print(json.dumps(summary(out), indent=1))


if __name__ == "__main__":
    main()
