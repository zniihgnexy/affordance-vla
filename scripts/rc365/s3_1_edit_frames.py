"""AFFO-59 S3-1, single-field edits, stage 1 (CPU, training environment): snapshots a few steps before the first
contact, with the edits of `affordance_vla.analysis.field_edits` (approach, closing, motion; each with its
random-axis controls).

For every (task, episode, offset) of `configs/rc365/s3_1/edits.yaml`: the three camera images and instruction as the
training loader packs them, the demonstrated chunk, the demonstrated plan, and per field the three edited plans (real,
control 0, control 1), their expected chunk changes, masks and sizes, and whether the edit is defined (`valid`).
Writes `<out>/snapshots.npz` and `snapshots_meta.json`. No simulator, no GPU.

  PYTHONPATH=$W/repos/starVLA_rc365:. /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_edit_frames.py \
      --config configs/rc365/s3_1/edits.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s1_2_q7_frames import ROBOT, relative_dir  # noqa: E402

from affordance_vla.analysis.field_edits import field_edits  # noqa: E402
from affordance_vla.config import git_commit, load_config  # noqa: E402
from affordance_vla.training.rc365_plan_data import PlanTable  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    c = cfg["edits"]
    from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset

    data_cfg = OmegaConf.create(load_config(REPO / "configs/rc365/plan_obedience/R2.yaml"))["datasets"]["vla_data"]
    keys = ("images", "chunk", "gripper", "plan_demo", "plan", "label_change", "mask", "valid", "size")
    columns: dict[str, list] = {k: [] for k in keys}
    meta: list[dict] = []
    for task in c["tasks"]:
        table = PlanTable(W / c["plan_table"], [task])
        episodes = sorted(table.by_task.get(task, []))
        order = np.random.default_rng([c["seed"], zlib.crc32(task.encode())]).permutation(len(episodes))
        dataset = make_LeRobotSingleDataset(W / c["data_root"], relative_dir(c, task), ROBOT,
                                            delete_pause_frame=False, data_cfg=data_cfg)
        for episode in [episodes[i] for i in order[:c["episodes_per_task"]]]:
            plan = table.episodes[(task, episode)]
            for offset in c["step_offsets"]:
                step = plan.event_step - offset
                if step < 0:
                    continue
                sample = dataset._pack_sample(dataset.transforms(dataset.get_step_data(episode, step)))
                chunk = np.asarray(sample["action"], dtype=np.float32)
                demo = plan.plans[step]
                per_field = []
                for field in c["fields"]:
                    rng = np.random.default_rng([c["seed"], zlib.crc32(f"{task}/{episode}/{step}/{field}".encode())])
                    per_field.append(field_edits(demo, chunk, step, plan.event_step, field, rng, c))
                if not any(e[0].valid for e in per_field):
                    continue
                columns["images"].append(np.stack([np.asarray(im) for im in sample["image"]]))
                columns["chunk"].append(chunk)
                columns["gripper"].append(plan.rel[step])
                columns["plan_demo"].append(demo)
                columns["plan"].append(np.stack([[e.plan for e in edits] for edits in per_field]))
                columns["label_change"].append(np.stack([[e.label_change for e in edits] for edits in per_field]))
                columns["mask"].append(np.stack([[e.mask for e in edits] for edits in per_field]))
                columns["valid"].append([edits[0].valid for edits in per_field])
                columns["size"].append([[e.size_rad for e in edits] for edits in per_field])
                meta.append({"task": task, "episode": episode, "step": step, "offset": offset,
                             "lang": str(sample["lang"]), "event_step": plan.event_step, "kind": plan.event.kind})
        print(f"{task}: {sum(m['task'] == task for m in meta)} snapshots", flush=True)
    out = W / c["out"]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "snapshots.npz", **{k: np.stack(v) for k, v in columns.items()})
    valid = np.stack(columns["valid"])
    (out / "snapshots_meta.json").write_text(json.dumps(
        {"snapshots": meta, "fields": c["fields"], "edits": ["real"] + [f"control{k}" for k in range(c["controls"])],
         "valid_per_field": dict(zip(c["fields"], valid.sum(0).tolist())),
         "commit": git_commit(REPO), "config": c},
        indent=1, default=str))
    counts = dict(zip(c["fields"], valid.sum(0).tolist()))
    print(f"{len(meta)} snapshots, valid per field {counts} -> {out}", flush=True)


if __name__ == "__main__":
    main()
