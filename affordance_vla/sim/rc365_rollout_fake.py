"""A FAKE recorded rollout, to test the Mac's rollout viewer before a real evaluation has stored any (AFFO-25).

No policy runs. The states and the actions are a human demonstration's, the plan queries are made from its interaction
label (ORACLE, `rc365_label_episode`): every `chunk` steps until the touch the plan points at the contact, after it
there is no plan, as in AFFO-20's evaluation. `given="moved"` shifts the contact `shift_m` in a direction drawn from
the episode, in the base frame. The folder has the layout of AFFO-20's `record_states` (see `rc365_rollout`) and
`episode.json` carries `"fake": ...`, so a fake can never be mistaken for a policy's rollout. The plan vector is the
layout of `affordance_vla/plan/rc365_plan.py` (AFFO-20); see `rc365_rollout_draw.PLAN_SLICES`."""

from __future__ import annotations

import gzip
import json
import zlib
from pathlib import Path

import numpy as np

from affordance_vla.plan.rc365_joint_labels import joint_touches
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_rollout_draw import PLAN_SLICES, base_rotation

FAR_SCALE_M, NEAR_SCALE_M = 0.10, 0.02
KINDS = ("grasp", "slide", "hinge")
BASE_BODY = "mobilebase0_base"


def demo_actions(ds: Path, ep: int) -> np.ndarray:
    """The 12-d actions of a demonstration (LeRobot parquet; needs pyarrow, which the simulator env has)."""
    import pyarrow.parquet as pq

    path = next(ds.glob(f"data/*/episode_{ep:06d}.parquet"))
    return np.stack(pq.read_table(path).column("action").to_pylist()).astype(np.float32)


def plan_event(result: dict, window: str = "end") -> dict:
    """The one event of an episode as a plan wants it, world frame: kind, contact, approach, closing, motion, turn."""
    event = result["events"][0]
    rot = np.asarray(event["ee_rot"], dtype=float).reshape(3, 3)
    out = dict(approach=rot[:, 2], closing=rot[:, 0], motion=np.zeros(3), turn=np.zeros(3), step=int(event["step"]))
    if event["kind"] != "part":
        return dict(out, kind="grasp", contact=np.asarray(event["grasp_centre"], dtype=float))
    touch = joint_touches([result])[0]
    direction, turn = touch.direction(window), touch.turn(window)
    return dict(out, kind=touch.joint_type, contact=touch.contact,
                motion=np.zeros(3) if direction is None else direction,
                turn=np.zeros(3) if turn is None or touch.joint_type == "slide" else turn)


def plan_vector(kind: str, contact: np.ndarray, gripper: np.ndarray, approach, closing, motion, turn) -> np.ndarray:
    """The 21-d plan: every vector in the base frame, `contact` and `gripper` positions in it."""
    reach = np.asarray(contact) - np.asarray(gripper)
    one_hot = np.zeros(len(KINDS))
    one_hot[KINDS.index(kind)] = 1.0
    out = np.zeros(21)
    for name, value in (("reach_far", reach / FAR_SCALE_M), ("reach_near", np.tanh(reach / NEAR_SCALE_M)),
                        ("approach", approach), ("closing", closing), ("motion", motion), ("turn", turn),
                        ("kind", one_hot)):
        out[PLAN_SLICES[name]] = value
    return out


def _base_and_gripper(env) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(base position, base rotation, gripper position) in the world, in the current state."""
    import mujoco

    model, data = env.sim.model._model, env.sim.data._data
    base = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)].copy()
    return base, base_rotation(env), data.site_xpos[env.robots[0].eef_site_id["right"]].copy()


def shifted(rng: np.random.Generator, shift_m: float) -> np.ndarray:
    direction = rng.normal(size=3)
    return shift_m * direction / np.linalg.norm(direction)


def record_fake(env, ds: Path, episode: dict, ep: int, task: str, result: dict, given: str, out_root: Path,
                chunk: int = 8, shift_m: float = 0.10) -> Path:
    """Write `<out_root>/states/<task>_A_<given>_<ep>/` for the demonstration `ep` (already loaded as `episode`)."""
    rc.reset_to_episode(env, episode)
    plan = plan_event(result)
    seed = zlib.crc32(f"fake/{task}/{ep}".encode()) % 2**31
    shift = shifted(np.random.default_rng(seed), shift_m) if given == "moved" else np.zeros(3)
    queries = []
    for step in range(0, len(episode["states"]), chunk):
        rc.set_state(env, episode["states"][step])
        base, rot, gripper = _base_and_gripper(env)
        to_base = rot.T
        if step < plan["step"]:
            contact_b = to_base @ (plan["contact"] - base) + shift
            vector = plan_vector(plan["kind"], contact_b, to_base @ (gripper - base), to_base @ plan["approach"],
                                 to_base @ plan["closing"], to_base @ plan["motion"], to_base @ plan["turn"])
            queries.append(dict(step=step, plan=vector.tolist(), contact=contact_b.tolist(),
                                contact_world=(base + rot @ contact_b).tolist()))
        else:
            queries.append(dict(step=step, plan=[0.0] * 21, contact=None, contact_world=None))
            break
    first_win = None
    for step, state in enumerate(episode["states"]):
        rc.set_state(env, state)
        if first_win is None and env._check_success():
            first_win = step
    actions = demo_actions(ds, ep)
    out = out_root / "states" / f"{task}_A_{given}_{ep:03d}"
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "model.xml.gz", "wt") as handle:
        handle.write(episode["model"])
    (out / "ep_meta.json").write_text(json.dumps(episode["ep_meta"], default=str))
    np.savez_compressed(out / "states.npz", states=episode["states"].astype(np.float32))
    np.save(out / "actions.npy", actions)
    info = dict(seed=seed, success=first_win is not None, first_success_step=first_win, steps=len(actions),
                lang=episode["ep_meta"].get("lang", ""),
                plan=dict(given=given, kind="part" if plan["kind"] != "grasp" else "grasp", shift=shift.tolist(),
                          event_step=plan["step"]),
                plan_queries=queries,
                fake=f"states and actions of the human demonstration {task} episode {ep}; the plan is its ORACLE "
                     "interaction label; no policy ran")
    (out / "episode.json").write_text(json.dumps(info, default=str))
    (out_root / "summary.json").write_text(json.dumps({"model": "FAKE (demonstration, no policy)"}))
    return out
