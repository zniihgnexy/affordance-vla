"""S4-1 round 3: self-swap control for type (a) of the mug (server, CPU only, <= 12 processes).

Same code path as `s4_1_gen_swap.py` (`rc365_cf_swap.build_mug`, then `rc365_cf.execute`), but every source
demonstration's mug is replaced by ITSELF (its own `mjcf_path`), once per alignment. If the swap path is sound, the
source grasp is carried over unchanged and the rollouts should succeed as the demonstration did. A third row per source
demonstration (`align = "source"`) is the ceiling of the tracker: the source scene itself, the source gripper path, the
same `execute`. Nothing is written as a sample; one record per attempt goes to
`<out>/counterfactual_selfcheck/mug_self_swap.json` (with the mug's mass in the scene, `mug_mass_kg`).

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_swap_selfcheck.py --config configs/affordance/s4_1_category.yaml \
      --set counterfactual.n_demos=40 --set counterfactual.workers=10
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import traceback
from pathlib import Path

import numpy as np
from s4_1_gen_counterfactual import collect_jobs  # noqa: E402  (same folder)

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config
from affordance_vla.sim import rc365_cf as sim
from affordance_vla.sim import rc365_cf_sample as cs
from affordance_vla.sim import rc365_cf_swap as swap
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_episodes import instance_key

TASK = "CoffeeSetupMug"
WORK = "/mnt/nas/xinyizheng/affordance_vla"


def mass(env, root: str) -> float:
    return float(env.sim.model.body_mass[env.sim.model.body_name2id(root)])


def decompose(env, job: dict, cfg: dict, work: Path, out: Path, model) -> list[dict]:
    carry = bool(cfg["counterfactual"].get("swap_carry_demo"))
    """Which half of the swap breaks a demonstration? `scene_only`: the swapped scene with the source gripper path;
    `path_only`: the source scene with the retargeted gripper path (both for the mug swapped for itself, as_placed)."""
    ds = rc.dataset_dir(work / cfg["data_root"], TASK, "pretrain")
    src = cs.load_source(env, ds, TASK, job["episode"], job["event"])
    labels = dict(np.load(out / "labels" / TASK / f"episode_{job['episode']:06d}/category_event.npz"))
    cfg_obj = next(c for c in src.episode["ep_meta"]["object_cfgs"] if c["name"] == src.event["object"])
    built = swap.build_mug(env, src, model, labels, cfg_obj["info"]["mjcf_path"], "as_placed", carry)
    base = {"task": TASK, "source_episode": job["episode"], "instance": instance_key(cfg_obj["info"]["mjcf_path"])}
    rows = []
    for align, episode, targets in (
        ("scene_only", built.src.episode, src.eef),
        ("path_only", src.episode, built.targets),
    ):
        roll = sim.execute(env, episode, targets, src.close)
        rows.append(base | {"align": align, "success": bool(roll.success), "holds": roll.holds})
    return rows


def one(env, job: dict, cfg: dict, work: Path, out: Path, model) -> list[dict]:
    carry = bool(cfg["counterfactual"].get("swap_carry_demo"))
    ds = rc.dataset_dir(work / cfg["data_root"], TASK, "pretrain")
    src = cs.load_source(env, ds, TASK, job["episode"], job["event"])
    labels = dict(np.load(out / "labels" / TASK / f"episode_{job['episode']:06d}/category_event.npz"))
    cfg_obj = next(c for c in src.episode["ep_meta"]["object_cfgs"] if c["name"] == src.event["object"])
    path = cfg_obj["info"]["mjcf_path"]
    rows = []
    rc.reset_to_episode(env, src.episode)
    root = env.objects[src.event["object"]].root_body
    roll = sim.execute(env, src.episode, src.eef, src.close)
    rows.append(
        {"task": TASK, "source_episode": job["episode"], "instance": instance_key(path), "align": "source"}
        | {"success": bool(roll.success), "mug_mass_kg": mass(env, root), "holds": roll.holds}
    )
    for align in swap.ALIGN:
        row = {"task": TASK, "source_episode": job["episode"], "instance": instance_key(path), "align": align}
        try:
            built = swap.build_mug(env, src, model, labels, path, align, carry)
        except Exception:
            built = None
            row["skipped"] = " | ".join(traceback.format_exc().strip().splitlines()[-3:])
        if built is None:
            row.setdefault("skipped", "the new scene does not take the source state")
        else:
            roll = sim.execute(env, built.src.episode, built.targets, src.close)
            row |= {
                "success": bool(roll.success),
                "success_step": roll.success_step,
                "holds": roll.holds,
                "hold_converged": roll.hold_converged,
                "arrival_err": list(roll.arrival_err),
                "info": built.info,
                "mug_mass_kg": mass(env, env.objects[src.event["object"]].root_body),
            }
        rows.append(row)
    return rows


def worker(jobs: list[dict], cfg: dict, work: str, out: str, dest: str, mode: str = "control") -> None:
    work_p, out_p = Path(work), Path(out)
    model = cat.load_model(out_p / "model" / "mug_handle.npz")
    env = None
    for job in jobs:
        log = Path(dest) / f"episode_{job['episode']:06d}.json"
        if log.exists():
            continue
        try:
            env = env or rc.make_env(rc.dataset_dir(work_p / cfg["data_root"], TASK, "pretrain"))
            rows = {"decompose": decompose}.get(mode, one)(env, job, cfg, work_p, out_p, model)
            log.write_text(json.dumps(rows, indent=1, default=float))
            print(f"{job['episode']:04d} " + " ".join(str(r.get("success")) for r in rows), flush=True)
        except Exception:
            print(f"{job['episode']:04d} FAILED\n{traceback.format_exc()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--decompose", action="store_true", help="scene-only and path-only rollouts instead of the control")
    args = ap.parse_args()
    mode = "decompose" if args.decompose else "control"
    repo = Path(__file__).resolve().parents[2]
    cfg = load_config(repo / args.config, args.set)
    work = Path(os.environ.get("W", WORK))
    out = work / cfg["out"]
    carry = cfg["counterfactual"].get("swap_carry_demo")
    base = out / ("counterfactual_selfcheck_carry_demo" if carry else "counterfactual_selfcheck")
    dest = base / {"decompose": "mug_decomposed"}.get(mode, "mug_episodes")
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in collect_jobs(cfg, work) if j["task"] == TASK]
    n = min(cfg["counterfactual"]["workers"], len(jobs))
    print(f"{len(jobs)} source demonstrations x {len(swap.ALIGN)} alignments, {n} workers -> {dest}", flush=True)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(jobs[i::n], cfg, str(work), str(out), str(dest), mode)) for i in range(n)]
    [p.start() for p in procs]
    [p.join() for p in procs]
    rows = [r for f in sorted(dest.glob("episode_*.json")) for r in json.loads(f.read_text())]
    name = ("mug_self_swap_decomposed" if args.decompose else "mug_self_swap") + ".json"
    (base / name).write_text(json.dumps(rows, indent=1, default=float))
    for align in ("scene_only", "path_only") if args.decompose else ("source", *swap.ALIGN):
        mine = [r for r in rows if r["align"] == align]
        print(f"{align}: success {sum(1 for r in mine if r.get('success'))}/{len(mine)}", flush=True)

if __name__ == "__main__":
    main()
