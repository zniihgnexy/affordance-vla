"""S4-1: relabel the kept counterfactual samples with the label AT the new grasp (server, CPU only, <= 12 processes).

`s4_1_gen_counterfactual.py` wrote `labels/` of every kept sample with the label read at the field's peak near the new
contact; a grasp moved 1.5 cm along the handle then gets the same record as the source. A counterfactual record has to
move with the grasp, so this pass reads the label at the surface point nearest to the new contact
(`CategoryModel.target(..., at=...)`, config key `exact_contact`) and writes `labels_moved/` next to `labels/`
(`labels/` is kept as it was). No new rollout: the states and actions of the sample are read from `sample.npz`.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_relabel_counterfactual.py --config configs/affordance/s4_1_category.yaml
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from s4_1_gen_counterfactual import moved_event  # noqa: E402  (same folder)

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config
from affordance_vla.sim import rc365_category as rcat
from affordance_vla.sim import rc365_cf as sim
from affordance_vla.sim import rc365_cf_sample as cs
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_templates import load_templates

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
LABELS = "labels_moved"


def relabel(sdir: Path, cfg: dict, work: Path, models: dict, templates: dict, envs: dict) -> dict:
    row = json.loads((sdir / "record.json").read_text())
    task, ep = row["task"], row["source_episode"]
    ds = rc.dataset_dir(work / cfg["data_root"], task, "pretrain")
    env = envs.get(task) or envs.setdefault(task, rc.make_env(ds))
    result = json.loads((work / cfg["extract"] / f"episodes/pretrain_{task}_{ep:04d}.json").read_text())
    src = cs.load_source(env, ds, task, ep, sim.pick_event(result, task))
    z = np.load(sdir / "sample.npz")
    episode = {
        "states": z["states"],
        "actions": z["actions"],
        "model": src.episode["model"],
        "ep_meta": {**src.episode["ep_meta"], "lang": row["instruction"]},
    }
    event = moved_event(src, SimpleNamespace(pose=z["grasp_obj_new"]), z["states"], src.ev + row["holds"], env)
    meta = {"sample": row["sample"], "task": task, "episode": ep, "seed": row["seed"], "lang": row["instruction"]}
    return rcat.label_episode(
        env, episode, event, task, {**cfg, "exact_contact": True}, models, templates, meta,
        sdir / LABELS, z["state"][:, 7:10], z["actions"][:, 6],
    )  # fmt: skip


def worker(dirs: list[str], cfg: dict, work: str, out: str) -> None:
    work_p, out_p = Path(work), Path(out)
    models = {k: cat.load_model(out_p / "model" / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    templates = load_templates(REPO / cfg["templates"])
    envs: dict = {}
    for d in dirs:
        sdir = Path(d)
        if (sdir / LABELS / "category_event.npz").exists():
            continue
        try:
            r = relabel(sdir, cfg, work_p, models, templates, envs)
            print(sdir.name, "label-to-new-contact %.2f cm" % r["demo_to_label_point_cm"], flush=True)
        except Exception:
            (out_p / "errors").mkdir(exist_ok=True)
            (out_p / "errors" / f"relabel_{sdir.name}.txt").write_text(traceback.format_exc())
            print(sdir.name, "FAILED", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    dirs = sorted(str(p.parent) for p in (out / "counterfactual/samples").glob("*/*/record.json"))[: args.limit]
    chunks = [dirs[i :: args.workers] for i in range(args.workers)]
    procs = [mp.Process(target=worker, args=(c, cfg, str(work), str(out))) for c in chunks if c]
    print(f"{len(dirs)} samples, {len(procs)} workers", flush=True)
    for p in procs:
        p.start()
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
