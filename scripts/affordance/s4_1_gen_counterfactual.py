"""S4-1: category-level paired counterfactuals of the pretrain human demonstrations (server, CPU only, <= 12 processes).

For each source demonstration and variant (mug: azimuth on the ring, place on the handle; drawer: place on the handle)
the grasp is changed, the gripper path retargeted object-centrically and executed closed loop; a success of the
environment's own check is kept: replayed again from the written actions (the replay record), rendered, labelled at
category level (frames + `category_event.npz`, same files as `s4_1_gen_labels.py`) and written under
`<out>/counterfactual/samples/<task>/<sample>/`. Every attempt is logged in `attempts/<task>/episode_XXXXXX.json`.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_gen_counterfactual.py --config configs/affordance/s4_1_category.yaml
  ... --only OpenDrawer:3                    # a few source demonstrations
  ... --summary                              # tables of the attempts (generation success per task, family, value)
  ... --assemble                             # the kept samples as LeRobot bundles under counterfactual/lerobot/
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_cf as cf
from affordance_vla.config import load_config, resolved
from affordance_vla.sim import rc365_category as rcat
from affordance_vla.sim import rc365_cf as sim
from affordance_vla.sim import rc365_cf_data as cfdata
from affordance_vla.sim import rc365_cf_sample as cs
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_templates import load_templates

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
TASKS = ("CoffeeSetupMug", "OpenDrawer")
KEY_AFTER = (-30, 0, 40)  # keyframes: approach, contact, post-contact (steps relative to the closing command), end


def sample_id(task: str, ep: int, family: str, value: float) -> str:
    return f"cf_{task}_{ep:04d}_{family}_{value:+.3f}"


def moved_event(src: cs.Source, new: cs.NewGrasp, exec_states: np.ndarray, step: int, env) -> dict:
    """The source event with the grasp carried to the new grasp: world rotation / points of the gripper moved by the
    change of the grasp in the object frame, from the source object pose to the executed one."""
    rc.set_state(env, exec_states[step])
    chg = new.pose @ cf.inv(src.grasp)
    to_new = sim.body_pose(env, src.body) @ chg @ cf.inv(src.obj[src.ev])
    event = dict(src.event)
    event["step"] = int(step)
    event["ee_rot"] = (to_new[:3, :3] @ np.asarray(src.event["ee_rot"]).reshape(3, 3)).ravel().tolist()
    event["grasp_centre"] = (to_new[:3, :3] @ np.asarray(src.event["grasp_centre"]) + to_new[:3, 3]).tolist()
    if src.event.get("points"):
        pts = np.asarray(src.event["points"]) @ to_new[:3, :3].T + to_new[:3, 3]
        event["points"] = pts.tolist()
    return event


def keep_sample(env, src, new, out, row, cfg, models, templates, sdir: Path, labels_dir: str = "labels") -> dict:
    """Replay, render, label and write one successful sample; returns the replay part of its record."""
    lang, changed = cs.instruction(src.task, src.episode["ep_meta"]["lang"], new)
    episode = {
        "states": np.asarray(out.states),
        "actions": np.asarray(out.actions),
        "model": src.episode["model"],
        "ep_meta": {**src.episode["ep_meta"], "lang": lang},
    }
    rep = cfdata.replay_render(env, episode)
    row.update(replay_success=rep["success"], replay_state_dev=rep["state_dev"], instruction=lang, changed=changed)
    if not rep["success"]:
        return row
    close_exec = src.close + out.holds
    event = moved_event(src, new, episode["states"], src.ev + out.holds, env)
    meta = {"sample": row["sample"], "task": src.task, "episode": src.episode_id, "seed": row["seed"], "lang": lang}
    sdir.mkdir(parents=True, exist_ok=True)
    for cam, frames in rep["frames"].items():
        cfdata.write_video(sdir / f"video_{cam}.mp4", frames)
    labels = rcat.label_episode(
        env,
        episode,
        event,
        src.task,
        cfg,
        models,
        templates,
        meta,
        sdir / labels_dir,
        rep["state"][:, 7:10],
        episode["actions"][:, 6],
    )
    eef_path = []
    for state in episode["states"]:
        rc.set_state(env, state)
        eef_path.append(sim.site_pose(env))
    n = len(episode["actions"])
    key = [int(np.clip(close_exec + d, 0, n - 1)) for d in KEY_AFTER] + [n - 1]
    np.savez_compressed(
        sdir / "sample.npz",
        actions=episode["actions"],
        state=rep["state"],
        states=episode["states"],
        eef_world=np.asarray(eef_path),
        source_eef_world=src.eef,
        source_obj_world=src.obj,
        grasp_obj_source=src.grasp,
        grasp_obj_new=new.pose,
        keyframes=np.asarray(key),
    )
    row.update(labels=labels, keyframes=key, close_exec=close_exec, steps=n, kept=True)
    (sdir / "record.json").write_text(json.dumps(row, indent=1, default=float))
    return row


def process(job: dict, cfg: dict, work: Path, out: Path, models: dict, templates: dict, envs: dict) -> list[dict]:
    task, ep = job["task"], job["episode"]
    log = out / "counterfactual/attempts" / task / f"episode_{ep:06d}.json"
    if log.exists():
        return json.loads(log.read_text())
    ds = rc.dataset_dir(work / cfg["data_root"], task, "pretrain")
    env = envs.get(task) or envs.setdefault(task, rc.make_env(ds))
    src = cs.load_source(env, ds, task, ep, job["event"])
    rows = []
    for family, value in cs.VARIANTS[task]:
        t0 = time.time()
        sid = sample_id(task, ep, family, value)
        row = {"sample": sid, "task": task, "source_episode": ep, "family": family, "value": value, "kept": False}
        row["seed"] = int(cfg["counterfactual"]["seed"]) * 100000 + ep
        new, rollout = cs.run_variant(env, src, family, value)
        if new is None:
            row["skipped"] = "outside the handle"
        else:
            row |= {
                "success": rollout.success,
                "success_step": rollout.success_step,
                "holds": rollout.holds,
                "hold_converged": rollout.hold_converged,
                "arrival_err": list(rollout.arrival_err),
                "side": new.side,
                "source_side": new.source_side,
                "info": new.info,
            }
            if not rollout.success:  # no video: the review renders the few it draws from these actions
                failed = out / "counterfactual/failed" / task / f"{sid}.npz"
                failed.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(failed, actions=np.asarray(rollout.actions), states=np.asarray(rollout.states))
            if rollout.success:
                row = keep_sample(
                    env, src, new, rollout, row, cfg, models, templates, out / "counterfactual/samples" / task / sid
                )
        row["seconds"] = time.time() - t0
        rows.append(row)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(rows, indent=1, default=float))
    return rows


def worker(jobs: list[dict], cfg: dict, work: str, out: str) -> None:
    work_p, out_p = Path(work), Path(out)
    models = {k: cat.load_model(out_p / "model" / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    templates = load_templates(REPO / cfg["templates"])
    envs = {}
    for job in jobs:
        try:
            rows = process(job, cfg, work_p, out_p, models, templates, envs)
            kept = sum(1 for r in rows if r.get("kept"))
            print(f"{job['task']} {job['episode']:04d} kept {kept}/{len(rows)}", flush=True)
        except Exception:
            (out_p / "errors").mkdir(exist_ok=True)
            (out_p / "errors" / f"cf_{job['task']}_{job['episode']:04d}.txt").write_text(traceback.format_exc())
            print(f"{job['task']} {job['episode']:04d} FAILED", flush=True)


def collect_jobs(cfg: dict, work: Path) -> list[dict]:
    jobs = []
    for task in TASKS:
        mine = []
        for p in sorted((work / cfg["extract"] / "episodes").glob(f"pretrain_{task}_*.json")):
            r = json.loads(p.read_text())
            event = sim.pick_event(r, task)
            if event is not None:
                mine.append({"task": task, "episode": r["episode"], "event": event})
        jobs += mine[: cfg["counterfactual"].get("n_demos") or None]
    return jobs


def _stats(rows: list[dict]) -> dict:
    """Generation counts of a set of attempt rows (of one task and one type)."""
    tried = [r for r in rows if "success" in r]
    kept = [r for r in rows if r.get("kept")]
    by: dict = {}
    for r in tried:
        k = f"{r['family']}={r['value']:+g}"
        d = by.setdefault(k, {"tried": 0, "env_success": 0, "kept": 0})
        d["tried"] += 1
        d["env_success"] += int(r["success"])
        d["kept"] += int(bool(r.get("kept")))
    return {
        "source_demos": len({r["source_episode"] for r in rows}),
        "variants_total": len(rows),
        "skipped_outside_handle": sum(1 for r in rows if "skipped" in r),
        "tried": len(tried),
        "env_success": sum(int(r["success"]) for r in tried),
        "replay_failed": sum(1 for r in tried if r["success"] and not r.get("replay_success")),
        "kept": len(kept),
        "success_rate": len(kept) / len(tried) if tried else None,
        "instruction_changed": sum(1 for r in kept if r["changed"]),
        "instruction_unchanged": sum(1 for r in kept if not r["changed"]),
        "max_replay_state_dev": max((r["replay_state_dev"] for r in kept), default=None),
        "by_variant": by,
    }


def _swap_instances(rows: list[dict]) -> dict:
    """Which pretrain instances the swapped-in objects were (tried / kept) in type (a)."""
    inst: dict = {}
    for r in rows:
        if "success" in r:
            d = inst.setdefault(r["instance"], {"tried": 0, "kept": 0})
            d["tried"] += 1
            d["kept"] += int(bool(r.get("kept")))
    return {"instances": inst}


def summary(out: Path) -> dict:
    """Generation success per task and per type. Per task: the round-1 numbers (type (b), the same instance, another
    grasp) at the top level, `swap` (type (a), another instance of the category, `rc365_cf_swap`) and `all` (both)."""
    att = out / "counterfactual/attempts"
    rows = [r for p in sorted(att.glob("*/*.json")) for r in json.loads(p.read_text())]
    res: dict = {}
    for task in TASKS:
        mine = [r for r in rows if r["task"] == task]
        grasp = [r for r in mine if not r["family"].startswith("swap_")]
        swap = [r for r in mine if r["family"].startswith("swap_")]
        res[task] = _stats(grasp) | {"swap": _stats(swap) | _swap_instances(swap), "all": _stats(mine)}
    return res


def load_sample(base: Path, d: Path) -> dict:
    """One kept sample of the run as `rc365_cf_data.write_bundle` takes it. A type (a) sample carries its own scene
    (`model.xml.gz`, `ep_meta.json`: the source scene with the swapped-in instance), the others use the source's."""
    rec = json.loads((d / "record.json").read_text())
    z = np.load(d / "sample.npz")
    if (d / "model.xml.gz").exists():
        with gzip.open(d / "model.xml.gz", "rb") as fh:
            model = fh.read().decode("utf-8")
        ep_meta = json.loads((d / "ep_meta.json").read_text())
    else:
        src = rc.load_episode(base, rec["source_episode"], actions=False)
        model, ep_meta = src["model"], src["ep_meta"]
    return {
        "actions": z["actions"],
        "state": z["state"],
        "states": z["states"],
        "instruction": rec["instruction"],
        "videos": {c: d / f"video_{c}.mp4" for c in cfdata.CAMERAS},
        "ep_meta": {**ep_meta, "lang": rec["instruction"]},
        "model": model,
        "labels": d / "labels_moved/category_event.npz",
    }


BUNDLES, ROOT = "lerobot_ab", "stage5_root_ab"  # round 2: (b) and (a) together; round 1's folders stay as they were


def assemble(cfg: dict, work: Path, out: Path) -> dict:
    res = {}
    for task in TASKS:
        base = rc.dataset_dir(work / cfg["data_root"], task, "pretrain")
        dirs = sorted((out / "counterfactual/samples" / task).glob("cf*"))
        samples = [load_sample(base, d) for d in dirs]
        res[task] = cfdata.write_bundle(out / "counterfactual" / BUNDLES / task / "lerobot", task, samples, base)
    res["stage5_root"] = str(link_stage5_root(cfg, work, out))
    return res


def link_stage5_root(cfg: dict, work: Path, out: Path) -> Path:
    """A data root for stage 5 made of symlinks only: the AFFO-16 `v1.0` tree and the counterfactual bundles under
    `category_cf/<task>/lerobot` (the paths of configs/rc365/data_registry_s4_1).
    The shared data folder is not touched."""
    root = out / "counterfactual" / ROOT
    (root / "category_cf").mkdir(parents=True, exist_ok=True)
    link = root / "v1.0"
    if not link.exists():
        link.symlink_to((work / cfg["data_root"] / "v1.0").resolve())
    for task in TASKS:
        dst = root / "category_cf" / task
        if not dst.exists():
            dst.symlink_to((out / "counterfactual" / BUNDLES / task).resolve())
    return root


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--only", nargs="*", default=None, help="TASK:EPISODE, e.g. OpenDrawer:3")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    if args.summary or args.assemble:
        res = assemble(cfg, work, out) if args.assemble else summary(out)
        name = "assembled.json" if args.assemble else "summary.json"
        (out / "counterfactual" / name).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    jobs = collect_jobs(cfg, work)
    if args.only:
        want = {tuple(x.split(":")) for x in args.only}
        jobs = [j for j in jobs if (j["task"], str(j["episode"])) in want]
    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (out / "counterfactual").mkdir(parents=True, exist_ok=True)
    (out / "counterfactual/gen_config.json").write_text(
        json.dumps(resolved(cfg, args.config, args.set, REPO) | {"commit": commit}, indent=2)
    )
    n = min(cfg["counterfactual"]["workers"], len(jobs))
    print(f"{len(jobs)} source demonstrations, {n} workers -> {out}/counterfactual", flush=True)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(jobs[i::n], cfg, str(work), str(out))) for i in range(n)]
    [p.start() for p in procs]
    [p.join() for p in procs]
    print(json.dumps(summary(out), indent=1))


if __name__ == "__main__":
    main()
