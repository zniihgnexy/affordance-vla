"""AFFO-53 Q7, stage 2 (CPU, training environment): the frames, labels and edits of the snapshots chosen in stage 1.

For each (task, episode, step) of `alternates_<task>.json`: the three camera images (224 x 224, exactly as the training
loader packs them), the instruction, the demonstrated 16 x 12 action chunk (normalised, the training label space), the
demonstrated plan, and the edits: the real alternative target and `controls` random-direction moves of the same size,
each with its plan vector, the label change and the mask of entries it defines (`affordance_vla.analysis.q7_snapshots`).
Writes `<out>/snapshots.npz` and `<out>/snapshots_meta.json`. No GPU.

  PYTHONPATH=$W/repos/starVLA_rc365:. /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q7_frames.py \
      --config configs/s1_2/q7.yaml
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
from affordance_vla.analysis.q7_snapshots import build_edit, control_contact  # noqa: E402
from affordance_vla.config import git_commit, load_config  # noqa: E402
from affordance_vla.sim.robocasa365 import dataset_dir  # noqa: E402
from affordance_vla.training.rc365_plan_data import PlanTable  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
ROBOT = "panda_omron_robocasa365"


def relative_dir(c: dict, task: str) -> str:
    """The lerobot folder of the human demonstrations of `task` in the config's split, relative to the data root."""
    root = W / c["data_root"]
    return str(dataset_dir(root, task, c.get("split", "pretrain")).relative_to(root))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    c = cfg["snapshots"]
    from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset

    data_cfg = OmegaConf.create(load_config(REPO / "configs/rc365/plan_obedience/R2.yaml"))["datasets"]["vla_data"]
    out = W / c["out"]
    columns: dict[str, list] = {k: [] for k in ("images", "chunk", "gripper", "plan_demo", "plan", "contact",
                                                "label_change", "mask", "size")}
    meta: list[dict] = []
    for task in c["tasks"]:
        found = json.loads((out / f"alternates_{task}.json").read_text())
        table = PlanTable(W / c["plan_table"], [task])
        dataset = make_LeRobotSingleDataset(W / c["data_root"], relative_dir(c, task), ROBOT,
                                            delete_pause_frame=False, data_cfg=data_cfg)
        for snap in found["snapshots"]:
            plan = table.episodes[(task, snap["episode"])]
            for step in snap["steps"]:
                sample = dataset._pack_sample(dataset.transforms(dataset.get_step_data(snap["episode"], step)))
                chunk = np.asarray(sample["action"], dtype=np.float32)
                rng = np.random.default_rng([c["seed"], zlib.crc32(f"{task}/{snap['episode']}/{step}".encode())])
                alt = np.asarray(snap["alternate"]["contact"])
                edits = [build_edit(plan, step, chunk, alt)]
                floor = plan.rel[:, 2].min() - 0.02
                radius = float(np.linalg.norm(alt - plan.event.contact))
                edits += [build_edit(plan, step, chunk, control_contact(rng, plan.event.contact, radius, floor))
                          for _ in range(c["controls"])]
                if any(e is None for e in edits):
                    continue
                columns["images"].append(np.stack([np.asarray(im) for im in sample["image"]]))
                columns["chunk"].append(chunk)
                columns["gripper"].append(plan.rel[step])
                columns["plan_demo"].append(plan.plans[step])
                columns["plan"].append(np.stack([e.plan for e in edits]))
                columns["contact"].append(np.stack([e.contact for e in edits]))
                columns["label_change"].append(np.stack([e.label_change for e in edits]))
                columns["mask"].append(np.stack([e.mask for e in edits]))
                columns["size"].append([e.size_m for e in edits])
                meta.append({"task": task, "episode": snap["episode"], "step": step, "lang": str(sample["lang"]),
                             "alternate": snap["alternate"]["name"], "category": snap["alternate"]["category"],
                             "distance_m": radius, "event_step": plan.event_step, "kind": plan.event.kind})
        print(f"{task}: {sum(m['task'] == task for m in meta)} snapshots", flush=True)
    arrays = {k: np.stack(v) for k, v in columns.items()}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "snapshots.npz", **arrays)
    (out / "snapshots_meta.json").write_text(json.dumps(
        {"snapshots": meta, "edits": ["real"] + [f"control{k}" for k in range(c["controls"])],
         "commit": git_commit(REPO),
         "config": cfg["snapshots"]}, indent=1, default=str))
    print(f"{len(meta)} snapshots -> {out}", flush=True)


if __name__ == "__main__":
    main()
