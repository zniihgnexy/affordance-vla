"""What the evaluation feeds a plan-following policy, and the states of recorded episodes (AFFO-20; simulator side).

`PlanFeed` joins the plan oracle (`rc365_plan_oracle.py`) with the way the plan reaches the model: mode `A` puts the
vector into the example (`plan`), mode `D` draws it on the two agent-view images. `StateRecorder` writes, for the first
episodes of a cell, what a viewer needs to replay them without the policy, in the layout of the demonstrations'
`extras/` folders (`affordance_vla/sim/robocasa365.py` reads `model.xml.gz`, `ep_meta.json`, `states.npz`): per
environment step the flattened simulator state (float32), the executed action, and per policy query the plan given.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from affordance_vla.sim.rc365_plan_draw import load_cameras
from affordance_vla.sim.rc365_plan_oracle import PlanOracle, inner_env
from affordance_vla.sim.rc365_policy_io import build_example


class PlanFeed:
    edit: str | None = None  # AFFO-83: name of an edit of the plan the policy is given (`_given`); None = as it is

    def __init__(self, stats: dict, task: str, mode: str, given: str, shift_m: float, record_pose: bool = False):
        self.oracle = self._make_oracle(stats, task, given, shift_m, record_pose)
        self.mode, self.cameras = mode, load_cameras()
        self.record_pose = record_pose
        self.queries: list[dict] = []

    def _make_oracle(self, stats: dict, task: str, given: str, shift_m: float, record_pose: bool):
        return PlanOracle(stats, task, given, shift_m, record_pose)

    def reset(self, env, seed: int, obs: dict) -> None:
        self.oracle.reset(env, seed, obs)
        self.queries = []

    def _given(self, plan: np.ndarray, obs: dict) -> np.ndarray:
        """The vector the policy is given for the oracle's `plan`; the default is the plan itself (AFFO-83 hook)."""
        return plan

    def example(self, obs: dict, step: int) -> dict:
        plan = self.oracle.plan(obs)
        given = self._given(plan, obs)
        contact = np.asarray(self.oracle.contact_now).tolist()
        world = np.asarray(self.oracle.contact_world_now).tolist()
        query = {"step": step, "plan": given.tolist(), "contact": contact, "contact_world": world}
        if given is not plan:  # an edit: log the vector the oracle made next to the one the policy got
            query |= {"plan_unedited": plan.tolist(), "edit": self.edit}
        self.queries.append(query)
        if self.mode == "none":  # the oracle only measures (a policy without a plan input)
            return build_example(obs)
        return build_example(obs, plan=given, plan_mode=self.mode, cameras=self.cameras)

    def after_step(self, obs: dict, action: dict) -> None:
        self.oracle.after_step(obs, bool(np.asarray(action["action.gripper_close"]).ravel()[0] > 0))

    def result(self) -> dict:
        return self.oracle.result()


class StateRecorder:
    """Simulator states and actions of one episode, written to `<root>/<name>/` by `save`."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def start(self, env, seed: int) -> None:
        self.env, self.seed = inner_env(env), seed
        self.states = [self._state()]
        self.actions: list[np.ndarray] = []

    def _state(self) -> np.ndarray:
        return np.asarray(self.env.sim.get_state().flatten(), dtype=np.float32)

    def step(self, action: dict) -> None:
        self.actions.append(np.concatenate([np.asarray(v, dtype=np.float32).ravel() for v in action.values()]))
        self.states.append(self._state())

    def save(self, name: str, record: dict, queries: list[dict]) -> Path:
        out = self.root / name
        out.mkdir(parents=True, exist_ok=True)
        with gzip.open(out / "model.xml.gz", "wt") as handle:
            handle.write(self.env.sim.model.get_xml())
        (out / "ep_meta.json").write_text(json.dumps(self.env.get_ep_meta(), default=str))
        np.savez_compressed(out / "states.npz", states=np.stack(self.states))
        np.save(out / "actions.npy", np.stack(self.actions) if self.actions else np.zeros((0, 12), np.float32))
        keep = {k: record[k] for k in ("seed", "success", "first_success_step", "steps", "plan", "lang") if k in record}
        (out / "episode.json").write_text(json.dumps({**keep, "plan_queries": queries}, default=str))
        return out
