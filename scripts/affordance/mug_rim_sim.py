"""Rim grasps of mugs of five shapes, closed loop in the simulator (AFFO-81; server, CPU only, <= 12 processes, no GPU).

Per (source demonstration, shape, seed): the demonstration's mug is replaced by the same mug stretched to the shape,
the category rim
template (`affordance_vla.affordance.mug_rim`) gives the grasp, a scripted path takes the gripper there and the
demonstration's lift is
replayed with the mug in the hand (`affordance_vla.sim.rc365_rim`). Every attempt is written to
`<out>/attempts/<id>.json`, with the grasp
moment (`moments/<id>.npz`) and key frames (`frames/<id>_<k>_<camera>.jpg`). An existing attempt file is never
overwritten.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/mug_rim_sim.py --config configs/affordance/mug_rim_v1.yaml
  ... --set out=runs/affordance_map_report/rim_pilot_a --only 14:tall_thin:0      # a pilot: another folder
  ... --summary                                                                    # counts by shape and reason,
  from the attempt files
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import numpy as np

from affordance_vla.config import load_config, resolved
from affordance_vla.sim import rc365_cf as sim
from affordance_vla.sim import rc365_cf_sample as cs
from affordance_vla.sim import rc365_rim as rim
from affordance_vla.sim import robocasa365 as rc

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
SURFACE_KEEP = 1500


def source_demos(cfg: dict, work: Path) -> list[dict]:
    """The `n_sources` demonstrations (evenly spaced over the sorted ones with a lifted mug grasp): {episode, event}."""
    found = []
    for p in sorted((work / cfg["extract"] / "episodes").glob(f"{cfg['source_split']}_{cfg['task']}_*.json")):
        r = json.loads(p.read_text())
        event = sim.pick_event(r, cfg["task"])
        if event is not None:
            found.append({"episode": int(r["episode"]), "event": event})
    idx = np.linspace(0, len(found) - 1, cfg["n_sources"]).round().astype(int)
    return [found[i] for i in idx]


def yaw_offset(cfg: dict, episode: int, seed: int) -> float:
    if seed == 0:
        return 0.0
    return float(np.random.default_rng(cfg["yaw_seed"] * 100000 + seed * 1000 + episode).uniform(-np.pi, np.pi))


def attempt_id(episode: int, shape: str, seed: int) -> str:
    return f"ep{episode:04d}_{shape}_s{seed}"


def save_frames(env, states: np.ndarray, steps: list[int], out: Path, aid: str, cfg: dict) -> None:
    from PIL import Image

    for k, step in enumerate(steps):
        rc.set_state(env, states[min(max(step, 0), len(states) - 1)])
        for cam in cfg["render"]["cameras"]:
            img = rc.render_view(env, cam, cfg["render"]["size"])["rgb"]
            Image.fromarray(img).save(out / "frames" / f"{aid}_{k}_{cam.replace('robot0_', '')}.jpg", quality=88)


def save_moment(env, scene, roll, rec: dict, out: Path, aid: str) -> None:
    """Mug surface and poses at the step the grip has closed (15 steps after the closing command), for the 3D figure."""
    step = min(rec["close_step"] + 15, len(roll.states) - 1)
    rc.set_state(env, np.asarray(roll.states)[step])
    rng = np.random.default_rng(0)
    keep = rng.choice(len(scene.surface.points), min(SURFACE_KEEP, len(scene.surface.points)), replace=False)
    np.savez_compressed(
        out / "moments" / f"{aid}.npz",
        surface_body=scene.surface.points[keep].astype("f4"),
        mug_pose=sim.body_pose(env, scene.body),
        site_pose=sim.site_pose(env),
        tips=rim.tip_positions(env),
        step=step,
    )


def process(job: dict, cfg: dict, work: Path, out: Path, envs: dict) -> dict:
    aid = attempt_id(job["episode"], job["shape"], job["seed"])
    path = out / "attempts" / f"{aid}.json"
    if path.exists():
        return json.loads(path.read_text())
    ds = rc.dataset_dir(work / cfg["data_root"], cfg["task"], cfg["source_split"])
    env = envs.get("env") or envs.setdefault("env", rc.make_env(ds))
    row = {
        "id": aid,
        "episode": job["episode"],
        "shape": job["shape"],
        "scale": cfg["shapes"][job["shape"]],
        "seed": job["seed"],
    }
    t0 = time.time()
    try:
        src = cs.load_source(env, ds, cfg["task"], job["episode"], job["event"])
        row["yaw_offset_rad"] = yaw_offset(cfg, job["episode"], job["seed"])
        res, scene, roll = rim.run_attempt(
            env, src, tuple(cfg["shapes"][job["shape"]]), row["yaw_offset_rad"], {**cfg["grasp"], **cfg["outcome"]}
        )
        row |= res
        steps = [res["close_step"] + d for d in cfg["render"]["steps_from_close"]] + [res["release_step"] - 1]
        save_moment(env, scene, roll, res, out, aid)
        save_frames(env, np.asarray(roll.states), steps, out, aid, cfg)
    except Exception:
        row |= {
            "success": False,
            "reason": "error",
            "error": " | ".join(traceback.format_exc().strip().splitlines()[-3:]),
        }
    row["seconds"] = time.time() - t0
    path.write_text(json.dumps(row, indent=1, default=float))
    return row


def worker(jobs: list[dict], cfg: dict, work: str, out: str) -> None:
    envs: dict = {}
    for job in jobs:
        row = process(job, cfg, Path(work), Path(out), envs)
        print(
            row["id"],
            row["reason"],
            f"lift {row.get('lift_peak_m', float('nan')):.3f}",
            f"{row['seconds']:.0f}s",
            flush=True,
        )


def summary(out: Path) -> dict:
    rows = [json.loads(p.read_text()) for p in sorted((out / "attempts").glob("*.json"))]
    table: dict = {}
    for r in rows:
        d = table.setdefault(r["shape"], {"tried": 0, "success": 0, "reasons": {}})
        d["tried"] += 1
        d["success"] += int(r["success"])
        d["reasons"][r["reason"]] = d["reasons"].get(r["reason"], 0) + 1
    return {"attempts": len(rows), "by_shape": table}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--only", nargs="*", default=None, help="EPISODE:SHAPE:SEED, e.g. 14:tall_thin:0")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    if args.summary:
        text = json.dumps(summary(out), indent=1)
        (out / "summary.json").write_text(text)
        print(text)
        return
    for sub in ("attempts", "moments", "frames"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    conf_path = out / "config.json"
    if not conf_path.exists():
        conf_path.write_text(json.dumps(resolved(cfg, args.config, args.set, REPO), indent=2))
    demos = source_demos(cfg, work)
    jobs = [
        {"episode": d["episode"], "event": d["event"], "shape": s, "seed": k}
        for d in demos
        for k in range(cfg["seeds"])
        for s in cfg["shapes"]
    ]
    if args.only:
        want = {tuple(x.split(":")) for x in args.only}
        jobs = [j for j in jobs if (str(j["episode"]), j["shape"], str(j["seed"])) in want]
    n = max(1, min(cfg["workers"], len(jobs)))
    print(f"{len(jobs)} attempts, {n} workers -> {out}", flush=True)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(jobs[i::n], cfg, str(work), str(out))) for i in range(n)]
    [p.start() for p in procs]
    [p.join() for p in procs]


if __name__ == "__main__":
    main()
