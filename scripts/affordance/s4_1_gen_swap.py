"""S4-1 round 2: counterfactuals of type (a), the same scene with another instance of the same category
(server, CPU only, <= 12 processes).

Per source pretrain demonstration (the same ones as `s4_1_gen_counterfactual.py`): `K` other instances of the PRETRAIN
split (mug models / cabinet handle models; never the target split, the S4-0 test shapes or the held-out handles) replace
the demonstrated one; the gripper path is retargeted to the grasp the category label asks for on the new instance
(`affordance_vla.sim.rc365_cf_swap`) and executed closed loop. Mug: `handle_aligned` (the new mug is turned so that its
handle is where the source handle was) and `as_placed` (the source's yaw). Successes are replayed, rendered and labelled
at category level (`labels_moved/`, the label read at the new contact) and written under
`<out>/counterfactual/samples/<task>/cfa_<...>/` with the new scene's `model.xml.gz` and `ep_meta.json`; every attempt
is logged in `attempts/<task>/swap_episode_XXXXXX.json`. The instances used are in each record.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_gen_swap.py --config configs/affordance/s4_1_category.yaml
  ... --only OpenDrawer:3        # a few source demonstrations
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import numpy as np
from s4_1_gen_counterfactual import collect_jobs, keep_sample  # noqa: E402  (same folder)

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config
from affordance_vla.sim import rc365_cf as sim
from affordance_vla.sim import rc365_cf_sample as cs
from affordance_vla.sim import rc365_cf_swap as swap
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_templates import load_templates
from affordance_vla.sim.rc365_episodes import instance_key

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
KIND = {"CoffeeSetupMug": "mug_handle", "OpenDrawer": "drawer_handle"}
FAMILY = {"CoffeeSetupMug": "swap_mug", "OpenDrawer": "swap_handle"}


def pretrain_handles(out: Path) -> list[str]:
    """Handle models of the pretrain split: the ones with a surface in the drawer model's build (pretrain demos)."""
    return sorted(p.stem for p in (out / "model/drawer_surfaces").glob("CabinetHandle*.npz"))


def choices(task: str, src: cs.Source, out: Path, count: int, seed: int) -> list[tuple[str, str]]:
    """(instance key, path or handle model, alignment) to try for one source demonstration, seeded by the episode."""
    rng = np.random.default_rng(seed)
    if task == "CoffeeSetupMug":
        cfg = next(c for c in src.episode["ep_meta"]["object_cfgs"] if c["name"] == src.event["object"])
        mugs = swap.pretrain_mugs()
        pool = sorted(k for k in mugs if k != instance_key(cfg["info"]["mjcf_path"]))
        picked = [pool[i] for i in rng.choice(len(pool), count, replace=False)]
        return [(k, mugs[k], a) for k in picked for a in swap.ALIGN]
    own = swap.handle_model_of(src.episode["model"], src.event["part"])
    pool = [h for h in pretrain_handles(out) if h != own]
    return [(h, h, "") for h in (pool[i] for i in rng.choice(len(pool), count, replace=False))]


def sample_id(task: str, ep: int, key: str, align: str) -> str:
    return f"cfa_{task}_{ep:04d}_{key.split('/')[-1]}" + (f"_{align}" if align else "")


def attempt(env, src, task, labels, model, key, path, align, carry_demo=False):
    if task == "CoffeeSetupMug":
        return swap.build_mug(env, src, model, labels, path, align, carry_demo)
    return swap.build_handle(env, src, model, labels, path, carry_demo)


def write_scene(sdir: Path, episode: dict) -> None:
    with gzip.open(sdir / "model.xml.gz", "wb") as fh:
        fh.write(episode["model"].encode("utf-8"))
    (sdir / "ep_meta.json").write_text(json.dumps(episode["ep_meta"], default=float))


def process(job: dict, cfg: dict, work: Path, out: Path, models: dict, templates: dict, envs: dict) -> list[dict]:
    task, ep = job["task"], job["episode"]
    log = out / "counterfactual/attempts" / task / f"swap_episode_{ep:06d}.json"
    if log.exists():
        return json.loads(log.read_text())
    ds = rc.dataset_dir(work / cfg["data_root"], task, "pretrain")
    env = envs.get(task) or envs.setdefault(task, rc.make_env(ds))
    src = cs.load_source(env, ds, task, ep, job["event"])
    labels = dict(np.load(out / "labels" / task / f"episode_{ep:06d}/category_event.npz"))
    seed = int(cfg["counterfactual"]["seed"]) * 100000 + ep
    rows = []
    for key, path, align in choices(task, src, out, cfg["counterfactual"].get("swap_instances", 4), seed + 777):
        t0 = time.time()
        sid = sample_id(task, ep, key, align)
        row = {"sample": sid, "task": task, "source_episode": ep, "family": FAMILY[task], "value": 0.0}
        row |= {"instance": key, "align": align, "kept": False, "seed": seed}
        try:
            carry = bool(cfg["counterfactual"].get("swap_carry_demo"))
            built = attempt(env, src, task, labels, models[KIND[task]], key, path, align, carry)
        except Exception:
            built = None
            row["skipped"] = "scene or label failed: " + " | ".join(traceback.format_exc().strip().splitlines()[-3:])
        if built is None:
            row.setdefault("skipped", "the new scene does not take the source state")
        else:
            roll = sim.execute(env, built.src.episode, built.targets, src.close)
            row |= {
                "success": roll.success,
                "success_step": roll.success_step,
                "holds": roll.holds,
                "hold_converged": roll.hold_converged,
                "arrival_err": list(roll.arrival_err),
                "side": built.new.side,
                "source_side": built.new.source_side,
                "info": built.new.info | built.info,
            }
            if roll.success:
                sdir = out / "counterfactual/samples" / task / sid
                try:
                    row = keep_sample(
                        env, built.src, built.new, roll, row, {**cfg, "exact_contact": True}, models, templates, sdir,
                        "labels_moved",
                    )  # fmt: skip
                except ValueError as err:  # the category label cannot be read at the new contact: not kept, logged
                    row |= {"kept": False, "label_error": str(err)}
                    if sdir.exists():
                        sdir.rename(sdir.with_name(sid + "_label_error"))
                if row.get("kept"):
                    write_scene(sdir, built.src.episode)
            else:
                failed = out / "counterfactual/failed" / task / f"{sid}.npz"
                failed.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(failed, actions=np.asarray(roll.actions), states=np.asarray(roll.states))
                scene = failed.parent / f"{sid}_scene"
                scene.mkdir(exist_ok=True)
                write_scene(scene, built.src.episode)
        row["seconds"] = time.time() - t0
        rows.append(row)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(rows, indent=1, default=float))
    return rows


def worker(jobs: list[dict], cfg: dict, work: str, out: str) -> None:
    work_p, out_p = Path(work), Path(out)
    models = {k: cat.load_model(out_p / "model" / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    templates = load_templates(REPO / cfg["templates"])
    envs: dict = {}
    for job in jobs:
        try:
            rows = process(job, cfg, work_p, out_p, models, templates, envs)
            print(
                f"{job['task']} {job['episode']:04d} kept {sum(1 for r in rows if r.get('kept'))}/{len(rows)}",
                flush=True,
            )
        except Exception:
            (out_p / "errors").mkdir(exist_ok=True)
            (out_p / "errors" / f"swap_{job['task']}_{job['episode']:04d}.txt").write_text(traceback.format_exc())
            print(f"{job['task']} {job['episode']:04d} FAILED", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--only", nargs="*", default=None, help="TASK:EPISODE, e.g. OpenDrawer:3")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    jobs = collect_jobs(cfg, work)
    if args.only:
        want = {tuple(x.split(":")) for x in args.only}
        jobs = [j for j in jobs if (j["task"], str(j["episode"])) in want]
    n = min(cfg["counterfactual"]["workers"], len(jobs))
    print(f"{len(jobs)} source demonstrations, {n} workers -> {out}/counterfactual", flush=True)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(jobs[i::n], cfg, str(work), str(out))) for i in range(n)]
    [p.start() for p in procs]
    [p.join() for p in procs]


if __name__ == "__main__":
    main()
