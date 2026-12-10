"""S4-1: the test-time truth function on real scenes (server, CPU only).

For demonstrations of both platforms: reset the simulator to the demonstration, set the state at the grasp event and
call `rc365_category.category_truth_record(env, model, name)`, which uses no demonstration. The record is compared with
what the demonstration itself shows at that step (the demonstrated contact) and with the label written by
`s4_1_gen_labels.py` (which is snapped to the demonstrated contact). Prints and writes <out>/truth_check.json.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_truth_check.py --config configs/affordance/s4_1_category.yaml --n 3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config
from affordance_vla.sim import rc365_afford_scene as scene
from affordance_vla.sim import rc365_category as rcat
from affordance_vla.sim import robocasa365 as rc

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def gen_labels_module():
    spec = importlib.util.spec_from_file_location("s4_1_gen_labels", REPO / "scripts/affordance/s4_1_gen_labels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def truth_for(env, cfg: dict, work: Path, models: dict, templates: dict, job: dict) -> dict:
    """The test-time record of one demonstration's instance at its grasp event, with the comparisons."""
    task, ep = job["task"], job["episode"]
    ds = rc.dataset_dir(work / cfg["data_root"], task, job["split"])
    episode = rc.load_episode(ds, ep, actions=False)
    rc.reset_to_episode(env, episode)
    nt = scene.named_truth(env, episode, job["event"], task, cfg["surface_points"])
    insts = scene.enumerate_insts(env, episode, templates, nt.body, nt.kind, nt.role)
    named = insts[0]
    step = int(job["event"]["step"])
    rc.set_state(env, episode["states"][step])
    model = models[rcat.TASK_KIND[task]]
    name = named.name if model.is_mug else env.sim.model.body_id2name(named.body)
    record = rcat.category_truth_record(env, model, name, {"sample": f"{job['split']}_{task}_{ep:04d}"})
    geom = rcat.geometry(env, named)
    demo_base = geom.to_base_point(nt.contact_t)
    grasp = record.grasps[0]
    contact = np.asarray(grasp.point, float)
    closing_demo = geom.to_base_vec(nt.closing_t)
    cosang = abs(float(np.dot(np.asarray(grasp.closing), closing_demo) / np.linalg.norm(closing_demo)))
    return {
        "task": task,
        "episode": ep,
        "instance": job["instance"],
        "source": grasp.kind,
        "frame": record.frame,
        "contact_to_demo_cm": float(100 * np.linalg.norm(contact - demo_base)),
        "closing_to_demo_deg": float(np.degrees(np.arccos(np.clip(cosang, 0, 1)))),
        "motion_joint": record.motion.joint if record.motion is not None else None,
        "finite": bool(np.isfinite(contact).all()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--n", type=int, default=3, help="demonstrations per platform")
    ap.add_argument(
        "--out-file", default="truth_check.json", help="file name inside the run folder, or an absolute path"
    )
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    gl = gen_labels_module()
    models = {k: cat.load_model(out / "model" / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    templates = json.loads((REPO / cfg["templates"]).read_text())
    jobs = gl.collect_jobs(cfg, work, "pretrain")
    rows, envs = [], {}
    for task in ("CoffeeSetupMug", "OpenDrawer"):
        for job in [j for j in jobs if j["task"] == task][:: max(1, 100 // args.n)][: args.n]:
            env = envs.get(task) or envs.setdefault(
                task, rc.make_env(rc.dataset_dir(work / cfg["data_root"], task, job["split"]))
            )
            rows.append(truth_for(env, cfg, work, models, templates, job))
            print(json.dumps(rows[-1]), flush=True)
    target = out / args.out_file  # an absolute path replaces the run folder
    target.write_text(json.dumps(rows, indent=1))
    for task in ("CoffeeSetupMug", "OpenDrawer"):
        d = [r["contact_to_demo_cm"] for r in rows if r["task"] == task]
        a = [r["closing_to_demo_deg"] for r in rows if r["task"] == task]
        print(task, "contact-demo median %.1f cm, closing median %.1f deg" % (np.median(d), np.median(a)))


if __name__ == "__main__":
    main()
