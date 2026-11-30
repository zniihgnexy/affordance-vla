"""Replay a recorded RoboCasa365 demonstration state by state in the MuJoCo viewer, with its interaction labels drawn
and explained stage by stage (approach, contact, the part or object moving, success). The Mac counterpart of
`affordance_vla/sim/narration.py` for LIBERO; the window is `live_view.LiveView`, the labels `rc365_label_draw`.

No policy runs: every frame is a state the demonstration recorded. Labels are read from the same replay
(`rc365_label_episode.process`, the code of the server extraction), cached as json, and are simulator truth (ORACLE).
"""

from __future__ import annotations

import json
from pathlib import Path

from affordance_vla.sim import rc365_label_draw as draw
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.live_view import LiveView
from affordance_vla.sim.rc365_label_episode import jsonable, process

JOINT_MOVED = 0.02  # joint value change (rad or m) after which "the part moves" is said


def resolve_root(config: dict, default: str | None = None) -> Path:
    import os

    root = config.get("data_root") or os.environ.get("RC365_DATA") or default
    if not root:
        raise SystemExit("no dataset root: run `source envs/local/rc365_env.sh` or set RC365_DATA")
    return Path(root)


def list_demos(root: Path) -> list[dict]:
    """Every downloaded bundle: split, task, bundle folder and the number of episodes with a saved state."""
    found = []
    for lerobot in sorted(root.glob("v1.0/*/*/*/*/lerobot")):
        split, _category, task = lerobot.parts[-5:-2]
        found.append({"split": split, "task": task, "path": lerobot,
                      "episodes": len(list(lerobot.glob("extras/episode_*")))})
    return found


def episode_result(env, ds: Path, spec: dict, split: str, task: str, ep: int, cache: Path | None) -> dict:
    """The labels of one episode: read from the cache or computed by replaying the demonstration (a minute or so)."""
    target = None if cache is None else cache / f"{split}_{task}_{ep:04d}.json"
    if target is not None and target.is_file():
        return json.loads(target.read_text())
    result = jsonable(process(env, ds, spec, split, task, ep, (cache or Path(".")).parent / "surfaces_tmp"))
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result))
    return result


def joint_value(env, joint: str) -> float:
    model = env.sim.model._model
    import mujoco

    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    return float(env.sim.data._data.qpos[model.jnt_qposadr[joint_id]])


def explain_task(task: str, episode: dict, split: str, ep: int, labels: bool) -> None:
    meta = episode["ep_meta"]
    print(f"[task] {task} ({split} split, episode {ep}): \"{meta.get('lang', '')}\"")
    print(f"  kitchen layout {meta.get('layout_id')}, style {meta.get('style_id')}; {len(episode['states'])} recorded "
          "states, replayed at 20 Hz.")
    print("  A human demonstration: every frame is a simulator state the operator produced; no model runs here.")
    if labels:
        print("[labels] drawn from the replayed contacts and the joint of the touched part: simulator truth (ORACLE),")
        print("  not a model's prediction. orange dot = contact, blue line = closing line, orange arrow = approach,")
        print("  green arrow = where the part moves next, purple = a knob's turn axis with its sign.")


def replay(env, episode: dict, drawing: draw.Drawing | None, view: LiveView, show_labels: bool) -> bool:
    """Show every recorded state; narrate the stages. False if the user closed the window early."""
    markers, lines = (drawing.markers, drawing.lines) if drawing and show_labels else ((), ())
    stage_done = set()
    for step, state in enumerate(episode["states"]):
        rc.set_state(env, state)
        if drawing and show_labels:
            for name, at in (("approach", 0), ("contact", drawing.step)):
                if step >= at and name not in stage_done:
                    stage_done.add(name)
                    print(f"  step {step:4d}: {drawing.notes[name]}", flush=True)
            if (drawing.joint and "moves" not in stage_done and step > drawing.step
                    and abs(joint_value(env, drawing.joint) - drawing.q_start) > JOINT_MOVED):
                stage_done.add("moves")
                print(f"  step {step:4d}: the joint starts to move; {drawing.notes['motion']}", flush=True)
        if not view.show(env, markers, lines):
            return False
    if drawing and show_labels and not drawing.joint:
        print(f"  after the grasp: {drawing.notes['motion']}", flush=True)
    return True


def success_text(env) -> str:
    try:
        return "success" if env._check_success() else "not reached in the last state"
    except Exception as error:  # a task without a success check on this version
        return f"unknown ({error})"
