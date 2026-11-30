"""Policy rollouts of the RoboCasa365 evaluation as it recorded them (AFFO-20, `record_states`), for the Mac.

An evaluation run keeps, for the first episodes of every cell, `<run>/states/<task>_<cond>_<given>_<index>/` with
`model.xml.gz`, `ep_meta.json`, `states.npz` (one flattened simulator state per environment step, row 0 = after
reset), `actions.npy` (the executed 12-d actions) and `episode.json` (seed, success, first_success_step, steps,
`plan`: what the oracle measured, `plan_queries`: for every policy query the step, the 21-d plan vector in the robot
base frame, the plan's contact in the base and in the world frame). The folders have the layout of a demonstration's
`extras/`, so the scene is rebuilt and set state by state with `robocasa365.reset_to_episode` / `set_state`: no model
runs on the Mac.

This module finds, loads and narrates them; the plan drawing is `rc365_rollout_draw`, the pictures
`rc365_rollout_render`.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affordance_vla.sim.rc365_policy_io import ACTION_SLICES

CLOSE = ACTION_SLICES["action.gripper_close"][0]  # column of the gripper command in the 12-d action (> 0 closes)
PLAN_KINDS = ("grasp", "slide", "hinge")  # the one-hot at plan[18:21]


@dataclass(frozen=True)
class Rollout:
    folder: Path
    run: str  # the evaluation run the folder belongs to
    task: str
    condition: str
    given: str  # 'true' or 'moved': which contact the plan pointed at
    index: int
    info: dict  # episode.json

    @property
    def name(self) -> str:
        return self.folder.name

    @property
    def plan_kind(self) -> str:
        for query in self.info.get("plan_queries", []):
            kind = np.asarray(query["plan"][18:21])
            if kind.any():
                return PLAN_KINDS[int(np.argmax(kind))]
        return "none"


def parse_name(name: str) -> tuple[str, str, str, int]:
    """(task, condition, given, index) of a folder name `<Task>_<cond>_<given>_<index>`."""
    task, condition, given, index = name.rsplit("_", 3)
    return task, condition, given, int(index)


def find_rollouts(root: Path) -> list[Rollout]:
    """Every recorded rollout under `root` (an evaluation run, its states/ folder, or a folder of runs)."""
    root = Path(root)
    root = root.parent if root.name == "states" else root  # the states folder itself: look from its run
    out = []
    for info_file in root.glob("**/states/*/episode.json"):
        try:
            task, condition, given, index = parse_name(info_file.parent.name)
        except ValueError:  # a folder that is not named <Task>_<cond>_<given>_<index>
            continue
        run = info_file.parent.parent.parent.name
        out.append(Rollout(info_file.parent, run, task, condition, given, index, json.loads(info_file.read_text())))
    return sorted(out, key=lambda r: (r.run, r.task, r.condition, r.given, r.index))


def run_model(run_dir: Path) -> str:
    """The model the run's summary.json names ('-' when it names none)."""
    summary = run_dir / "summary.json"
    data = json.loads(summary.read_text()) if summary.is_file() else {}
    return next((data[k] for k in ("model", "train", "checkpoint", "name") if isinstance(data.get(k), str)), "-")


def table(rollouts: list[Rollout]) -> str:
    rows = [f"{'run':26s}{'model':30s}{'task':27s}{'cond':>5s}{'plan':>7s}{'kind':>7s}{'ep':>4s}{'steps':>6s}  result"]
    for r in rollouts:
        verdict = "success" if r.info.get("success") else "failure"
        verdict += "  [FAKE: no policy]" if r.info.get("fake") else ""
        rows.append(f"{r.run[:25]:26s}{run_model(r.folder.parent.parent)[:29]:30s}{r.task:27s}{r.condition:>5s}"
                    f"{r.given:>7s}{r.plan_kind:>7s}{r.index:4d}{r.info.get('steps', 0):6d}  {verdict}")
    return "\n".join(rows)


def select(rollouts: list[Rollout], task: str, episode: int, given: str | None, condition: str | None) -> Rollout:
    """The one rollout matching the options; an error naming the choices when none or several match."""
    hits = [r for r in rollouts if r.task == task and r.index == episode
            and given in (None, r.given) and condition in (None, r.condition)]
    if len(hits) != 1:
        options = "\n".join(f"  --given {r.given} --condition {r.condition}   ({r.run})" for r in hits)
        raise SystemExit(f"{len(hits)} rollouts of {task} episode {episode} match; "
                         + (f"pick one:\n{options}" if hits else "run `list` for what is there"))
    return hits[0]


def load_states(rollout: Rollout) -> dict:
    """states, model xml and meta of the rollout, as `robocasa365.reset_to_episode` wants them, and its actions."""
    folder = rollout.folder
    with gzip.open(folder / "model.xml.gz", "rt") as handle:
        model = handle.read()
    actions = folder / "actions.npy"
    return dict(states=np.load(folder / "states.npz")["states"], model=model,
                ep_meta=json.loads((folder / "ep_meta.json").read_text()),
                actions=np.load(actions) if actions.is_file() else np.zeros((0, 12), np.float32))


def narration(rollout: Rollout, actions: np.ndarray) -> list[tuple[int, str]]:
    """(step, sentence) in order: every policy query and what plan it carried, the gripper closing and opening, the
    plan ending, the first success."""
    info, events = rollout.info, []
    had_plan = False
    for query in info.get("plan_queries", []):
        plan = np.asarray(query["plan"])
        if plan[18:21].any():
            had_plan = True
            reach_cm = 10.0 * np.linalg.norm(plan[0:3])  # reach_far = (contact - gripper) / 10 cm
            events.append((query["step"], f"policy query: plan {PLAN_KINDS[int(np.argmax(plan[18:21]))]}, contact "
                           f"{_xyz(query['contact_world'])} m (world), {reach_cm:.0f} cm from the gripper; "
                           f"the plan given is the {rollout.given} one"))
        elif had_plan:
            events.append((query["step"], "policy query: no plan any more (the planned event has happened)"))
            had_plan = False
    closed = False
    for step, value in enumerate(actions[:, CLOSE] if len(actions) else []):
        if (value > 0) != closed:
            closed = value > 0
            events.append((step, "gripper closes" if closed else "gripper opens"))
    if info.get("first_success_step") is not None:
        events.append((int(info["first_success_step"]), "the task's own success check is met"))
    return sorted(events, key=lambda e: e[0])


def summary_lines(rollout: Rollout) -> list[str]:
    info, plan = rollout.info, rollout.info.get("plan") or {}
    lines = [f"[result] {'success' if info.get('success') else 'failure'} after {info.get('steps')} steps; "
             f"seed {info.get('seed')}; \"{info.get('lang', '')}\""]
    if plan:
        shift = np.asarray(plan.get("shift", [0, 0, 0]))
        lines.append(f"[plan] given: {plan.get('given')}"
                     + (f", moved {100 * np.linalg.norm(shift):.0f} cm from the true contact" if shift.any() else ""))
        for key, text in (("distance_to_true", "gripper to the true contact at the first event"),
                          ("distance_to_moved", "gripper to the moved contact at the first event")):
            if plan.get(key) is not None:
                lines.append(f"  {text}: {100 * plan[key]:.1f} cm")
    if info.get("fake"):
        lines.append(f"[FAKE] {info['fake']}")
    return lines


def _xyz(v) -> str:
    return "(" + ", ".join(f"{x:+.2f}" for x in v) + ")"
