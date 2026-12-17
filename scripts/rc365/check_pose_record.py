"""AFFO-59 check (CPU simulator): the pose record of the plan oracle, with a scripted policy and no GPU.

One short episode of a pick task: the policy closes the gripper at its first query (the first event). Checks that
the record (`first_event_pose`, `trace_quat`) exists only with `record_pose` on, and that the closing line from the
reported end-effector quaternion equals the gripper site's own x axis rotated into the base frame (the convention of the
plan's closing label).

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/check_pose_record.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.plan.rc365_plan import canonical_line, quat_to_mat  # noqa: E402
from affordance_vla.plan.rc365_pose import closing_line  # noqa: E402
from affordance_vla.sim import rc365_eval  # noqa: E402
from affordance_vla.sim.rc365_plan_feed import PlanFeed  # noqa: E402
from affordance_vla.sim.rc365_policy_io import action_steps  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def scripted_policy(example: dict) -> np.ndarray:
    chunk = np.zeros((16, 12), dtype=np.float32)
    chunk[:, 6] = 1.0  # close
    return chunk


def run(task: str, record_pose: bool) -> dict:
    stats = json.loads((W / "runs/rc365_plan/plan_stats_v2.json").read_text())
    env = rc365_eval.make_env(task, "A")
    feed = PlanFeed(stats, task, "A", "true", 0.10, record_pose)
    return rc365_eval.run_episode(env, scripted_policy, 1234, 24, 8, plan=feed)


def convention(task: str) -> tuple[list, list]:
    """Closing line from the observation's quaternion and from the gripper site's x axis (base frame), after 5 steps."""
    stats = json.loads((W / "runs/rc365_plan/plan_stats_v2.json").read_text())
    env = rc365_eval.make_env(task, "A")
    obs, _ = env.reset(seed=1234)
    feed = PlanFeed(stats, task, "A", "true", 0.10)
    feed.reset(env, 1234, obs)
    for _ in range(5):
        obs, *_ = env.step(action_steps(scripted_policy({}), 1)[0])
    oracle = feed.oracle
    site = oracle.data.site_xmat[oracle.rig.site].reshape(3, 3)
    from_site = canonical_line(quat_to_mat(obs["state.base_rotation"]).T @ site[:, 0])
    return from_site.tolist(), closing_line(obs["state.end_effector_rotation_relative"]).tolist()


def main() -> None:
    task = "PickPlaceCounterToCabinet"
    off = run(task, False)
    assert "first_event_pose" not in off["plan"] and "trace_quat" not in off, "default must add no field"
    on = run(task, True)
    assert on["plan"]["first_event_pose"] is not None and len(on["trace_quat"]) == len(on["trace"])
    print(task, "pose at the first event", on["plan"]["first_event_pose"])
    site, quat = convention(task)
    print(task, "closing line: site x axis", np.round(site, 4).tolist(), "quaternion y axis",
          np.round(quat, 4).tolist())
    assert abs(np.dot(site, quat)) > 0.999, "closing-line convention differs from the plan's label"
    print("ok")


if __name__ == "__main__":
    main()
