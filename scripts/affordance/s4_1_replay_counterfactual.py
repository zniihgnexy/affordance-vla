"""S4-1: replay one counterfactual sample in the simulator and check that it still succeeds (CPU only).

Two ways to name the sample:
  --sample cf_OpenDrawer_0000_slide_m_+0.030        a kept sample of the run folder (its recorded actions);
                                                     type (a): cfa_<task>_<episode>_<instance>[_<alignment>]
  --bundle <lerobot folder> --episode K              episode K of a bundle written by `s4_1_gen_counterfactual.py
                                                     --assemble` (read through the loaders of every RC365 run)
The actions are replayed from the first state of the episode; the environment's own success check at the end and the
largest difference to the recorded simulator states are printed. `--video out.mp4` also writes the left camera.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_replay_counterfactual.py --config configs/affordance/s4_1_category.yaml \
      --sample cf_OpenDrawer_0000_slide_m_+0.030 --video /tmp/replay.mp4
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

from affordance_vla.config import load_config
from affordance_vla.sim import rc365_cf_data as cfdata
from affordance_vla.sim import robocasa365 as rc

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
TASK_OF = {
    "cf_CoffeeSetupMug": "CoffeeSetupMug",
    "cf_OpenDrawer": "OpenDrawer",
    "cfa_CoffeeSetupMug": "CoffeeSetupMug",
    "cfa_OpenDrawer": "OpenDrawer",
}


def from_sample(cfg: dict, work: Path, sid: str) -> tuple[dict, Path, dict]:
    task = next(v for k, v in TASK_OF.items() if sid.startswith(k))
    sdir = work / cfg["out"] / "counterfactual/samples" / task / sid
    rec = json.loads((sdir / "record.json").read_text())
    base = rc.dataset_dir(work / cfg["data_root"], task, "pretrain")
    if (sdir / "model.xml.gz").exists():  # type (a): the source scene with another instance swapped in
        with gzip.open(sdir / "model.xml.gz", "rb") as fh:
            model = fh.read().decode("utf-8")
        ep_meta = json.loads((sdir / "ep_meta.json").read_text())
    else:
        src = rc.load_episode(base, rec["source_episode"], actions=False)
        model, ep_meta = src["model"], src["ep_meta"]
    z = np.load(sdir / "sample.npz")
    episode = {
        "states": z["states"],
        "actions": z["actions"],
        "model": model,
        "ep_meta": {**ep_meta, "lang": rec["instruction"]},
    }
    return episode, base, rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample")
    ap.add_argument("--bundle")
    ap.add_argument("--episode", type=int)
    ap.add_argument("--video")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, [])
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    if args.sample:
        episode, base, rec = from_sample(cfg, work, args.sample)
        print(
            "sample", args.sample, "| recorded success", rec.get("replay_success"), "| instruction:", rec["instruction"]
        )
    elif args.bundle and args.episode is not None:
        base = Path(args.bundle)
        episode = rc.load_episode(base, args.episode)
        print("bundle", base, "episode", args.episode, "| instruction:", episode["ep_meta"].get("lang"))
    else:
        sys.exit("give --sample, or --bundle and --episode")
    env = rc.make_env(base if args.sample is None else base)
    rep = cfdata.replay_render(env, episode, render=bool(args.video))
    print(
        f"replay: success {rep['success']} (step {rep['success_step']}), steps {len(episode['actions'])}, max state deviation {rep['state_dev']:.2e}"  # noqa: E501
    )
    if args.video:
        cfdata.write_video(Path(args.video), rep["frames"]["robot0_agentview_left"])
        print("video", args.video)
    sys.exit(0 if rep["success"] else 1)


if __name__ == "__main__":
    main()
