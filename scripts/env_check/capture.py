"""Run one equivalence check of an environment and write what it computed as arrays (AFFO-33).

Each check runs the same inputs under an interpreter and saves raw arrays; `compare.py` then compares two such
folders (the same check under the old environment and under the new one).

Usage (repo root, server; the interpreter is the one under test, its simulator variables come from the env scripts):
  source envs/server/libero_env.sh   && $LIBERO_PYTHON scripts/env_check/capture.py libero --out DIR
  source envs/server/robocasa365_env.sh && $RC365_PYTHON scripts/env_check/capture.py rc365-demo --out DIR
  ... rc365-eval --out DIR                      (scenes drawn as in the AFFO-16 evaluation)
  source envs/server/hot3d_env.sh    && python scripts/env_check/capture.py hot3d --out DIR
  $PY scripts/env_check/capture.py train-batches --out DIR   ($PY: the interpreter under test; starVLA's first batches)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
W = Path("/mnt/nas/xinyizheng/affordance_vla")


def libero(out: Path, log: str, steps: int) -> None:
    """Replay a logged LIBERO-PRO test episode (the actions the policy returned) and save what the simulator did."""
    from affordance_vla.sim.episode import make_env, max_steps_of, run_episode
    from affordance_vla.sim.logged_episode import LoggedPolicy, task_index
    from affordance_vla.sim.rollout_log import load_rollout_log

    path = Path(log)
    rollout = load_rollout_log(path, images=False)
    meta = rollout.meta
    suite, task, env = make_env(meta["suite"], task_index(path, meta), int(meta["seed"]))
    names = sorted(env.env.objects_dict)
    init_state = suite.get_task_init_states(task_index(path, meta))[int(meta["episode"])]
    n = min(len(rollout.actions), max_steps_of(meta["suite"]), steps)
    arrays, success = run_episode(env, LoggedPolicy(rollout.actions), meta["instruction"], init_state, names,
                                  meta["target"], n)
    arrays["success"] = np.array(success)
    arrays["sim_state"] = env.env.sim.get_state().flatten()
    np.savez(out / "libero.npz", **arrays)
    print(f"libero: {len(arrays['actions'])} steps, success={success}")


def _rc365_arrays(env, actions: np.ndarray) -> dict:
    sim = env.sim
    states = [sim.get_state().flatten()]
    for action in actions:
        env.step(action)
        states.append(sim.get_state().flatten())
    return {"states": np.array(states)}


def rc365_demo(out: Path, tasks: list[str], episodes: int, stride: int, size: int) -> None:
    """RoboCasa365 demonstrations: renders from saved states (rgb, depth, segmentation), open-loop action replay."""
    from affordance_vla.sim import robocasa365 as rc

    for task in tasks:
        ds = rc.dataset_dir(W / "data/robocasa365", task)
        env = rc.make_env(ds)
        for ep in range(episodes):
            episode = rc.load_episode(ds, ep)
            rc.reset_to_episode(env, episode)
            result = {}
            for t in range(0, len(episode["states"]), stride):
                rc.set_state(env, episode["states"][t])
                view = rc.render_view(env, rc.CAMERAS[0], size, True, True)
                result.update({f"t{t}_{k}": v for k, v in view.items()})
            rc.set_state(env, episode["states"][0])
            n = min(len(episode["actions"]) - 1, 150)
            result.update(_rc365_arrays(env.env if hasattr(env, "env") else env, episode["actions"][:n]))
            result["recorded_states"] = episode["states"][: n + 1]
            np.savez(out / f"rc365_demo_{task}_{ep}.npz", **result)
            print(f"rc365-demo {task} ep{ep}: {len(result)} arrays")
        env.close()


def rc365_eval(out: Path, evaluation: str, per_cell: int, steps: int, tasks: int) -> None:
    """Scenes drawn exactly as in an evaluation run (task, condition, seed from its episodes.jsonl), driven by the
    evaluation's own episode loop with a fixed action sequence in place of the policy; saves record and end state."""
    from affordance_vla.sim import rc365_eval as ev
    from affordance_vla.sim.rc365_policy_io import ACTION_DIM

    run = W / "runs/robocasa365_eval" / evaluation
    config = json.loads((run / "config.json").read_text())   # the task list, in the order the evaluation ran them
    cells: dict = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        cells.setdefault((row["task"], row["condition"]), []).append(row)
    chosen = [(key, row) for key, group in sorted(cells.items()) for row in group[:per_cell]
              if key[0] in config["tasks"][:tasks]]
    for (task, cond), row in chosen:
        env = ev.make_env(task, cond)
        rng = np.random.default_rng(0)
        chunks = rng.uniform(-0.3, 0.3, size=(steps, ACTION_DIM))
        record = ev.run_episode(env, lambda example: chunks, int(row["seed"]), steps, steps)
        record.pop("seconds"), record.pop("policy_seconds")
        key = hashlib.md5(f"{task}{cond}{row['seed']}".encode()).hexdigest()[:8]
        np.savez(out / f"rc365_eval_{task}_{cond}_{key}.npz", record=ev.record_line(record),
                 end_state=env.env.sim.get_state().flatten(), trace=np.array(record["trace"]))
        fields = ("lang", "layout_id", "style_id")
        same = all(record[k] == row[k] for k in fields)
        print(f"rc365-eval {task} {cond} seed {row['seed']}: scene equals the evaluation's record: {same}")
        env.close()


def hot3d(out: Path) -> None:
    """The AFFO-11 demo command; its outputs go to `out` and are compared file by file."""
    import os
    import subprocess

    cmd = [sys.executable, str(REPO / "scripts/data/hot3d_contact_demo.py"), "--out", str(out / "hot3d_demo")]
    subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": str(REPO)})


def _flatten(value, prefix: str, into: dict) -> None:
    """A batch (lists, dicts, PIL images, arrays, strings) as flat named arrays."""
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(v, f"{prefix}.{k}", into)
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _flatten(v, f"{prefix}[{i}]", into)
    else:
        into[prefix] = np.asarray(value)


def train_batches(out: Path, config: str, batches: int, batch_size: int) -> None:
    """The first batches of starVLA's data loader for the AFFO-16 base-policy config (no model, no GPU)."""
    import os
    import random

    import torch
    from omegaconf import OmegaConf

    starvla = Path(os.environ.get("STARVLA", W / "repos/starVLA_rc365"))
    os.chdir(starvla)
    sys.path[:0] = [str(starvla), str(REPO)]
    from starVLA.dataloader import build_dataloader

    cfg = OmegaConf.merge(OmegaConf.load(config), OmegaConf.from_dotlist([
        f"datasets.vla_data.data_root_dir={W / 'data/robocasa365'}",
        "datasets.vla_data.data_mix=affo16_rc365_pretrain_8tasks",
        f"datasets.vla_data.per_device_batch_size={batch_size}", "datasets.vla_data.num_workers=0",
        f"output_dir={out}"]))
    random.seed(42), np.random.seed(42), torch.manual_seed(42)
    loader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)
    arrays: dict = {}
    for i, batch in zip(range(batches), loader):
        _flatten(batch, f"batch{i}", arrays)
    np.savez(out / "train_batches.npz", **arrays)
    print(f"train-batches: {batches} batches of {batch_size}, {len(arrays)} arrays")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["libero", "rc365-demo", "rc365-eval", "hot3d", "train-batches"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", default=str(W / "runs/libero_pro/predicted_g1_hold_s10/libero_object_swap/task2_ep0.npz"))
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--tasks", nargs="+", default=["CoffeeSetupMug", "OpenDrawer", "TurnOffStove"])
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--stride", type=int, default=40)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--evaluation", default="affo16_eval_base_48000")
    ap.add_argument("--per-cell", type=int, default=1, help="rc365-eval: episodes per (task, condition)")
    ap.add_argument("--config", default=str(REPO / "configs/rc365/qwenoft_lora_rc365_8tasks.yaml"))
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--eval-tasks", type=int, default=2, help="rc365-eval: the first n tasks of the evaluation")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.check == "libero":
        libero(args.out, args.log, args.steps)
    elif args.check == "rc365-demo":
        rc365_demo(args.out, args.tasks, args.episodes, args.stride, args.size)
    elif args.check == "rc365-eval":
        rc365_eval(args.out, args.evaluation, args.per_cell, args.steps, args.eval_tasks)
    elif args.check == "hot3d":
        hot3d(args.out)
    else:
        train_batches(args.out, args.config, args.batches, args.batch_size)


if __name__ == "__main__":
    main()
