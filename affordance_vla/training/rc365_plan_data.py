"""Plan labels of the training samples (AFFO-20): the per-episode table of `scripts/rc365/build_plan_table.py`, and the
choice, per sample, of the plan the policy is given (the demonstrated one, a moved one, or none).

`PlanTable` is keyed by (task, episode) of the human PRETRAIN demonstrations; samples of any other episode (the
MimicGen demonstrations carry no plan: they cannot be replayed, see the record) get no plan and are left as they are.
Randomness comes from a generator the caller seeds per sample, so a run is reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affordance_vla.plan.rc365_plan import PLAN_DIM, PlanEvent, no_plan, plan_vector
from affordance_vla.training.rc365_plan_samples import EpisodePlan, moved_chunk, shifted_contact


def load_episode_plan(root: Path, task: str, episode: int) -> EpisodePlan:
    with np.load(Path(root) / task / f"episode_{episode:06d}.npz") as data:
        event = PlanEvent(str(data["kind"]), data["contact"], data["approach"], data["closing"], data["motion"],
                          data["turn"])
        return EpisodePlan(event, int(data["event_step"]), data["rel"], data["gripper"], data["plans"])


@dataclass(frozen=True)
class PlanChoice:
    """What a sample is given: the plan vector, the action chunk (rewritten for a moved plan) and its valid mask."""

    plan: np.ndarray  # (PLAN_DIM,)
    chunk: np.ndarray  # (H, 12)
    valid: np.ndarray  # (H, 12) bool: entries the loss uses
    kind: str  # 'none' | 'demo' | 'shift' | 'other'


class PlanTable:
    """Labelled episodes of one or more tasks, loaded once (about 1.5 MB per task)."""

    def __init__(self, root: Path, tasks: list[str]):
        self.episodes: dict[tuple[str, int], EpisodePlan] = {}
        self.by_task: dict[str, list[int]] = {}
        for task in tasks:
            for path in sorted((Path(root) / task).glob("episode_*.npz")):
                episode = int(path.stem.split("_")[1])
                self.episodes[(task, episode)] = load_episode_plan(root, task, episode)
                self.by_task.setdefault(task, []).append(episode)

    def has(self, task: str, episode: int) -> bool:
        return (task, episode) in self.episodes

    def choose(self, task: str, episode: int, step: int, chunk: np.ndarray, rng: np.random.Generator,
               p_moved: float, p_other: float = 0.0) -> PlanChoice:
        """The plan and chunk of a sample. With probability `p_moved` the contact is moved (a random shift, or with
        probability `p_other` of those the contact of another episode of the task); when the sample is too close to
        the event for that, or has no label, it keeps its demonstrated plan (or none)."""
        valid = np.ones(chunk.shape, dtype=bool)
        if not self.has(task, episode):
            return PlanChoice(no_plan(), chunk, valid, "none")
        episode_plan = self.episodes[(task, episode)]
        demo = PlanChoice(episode_plan.plans[min(step, len(episode_plan.plans) - 1)], chunk, valid, "demo")
        if p_moved <= 0 or rng.random() >= p_moved:
            return demo
        other = rng.random() < p_other
        if other:
            pick = self.episodes[(task, int(rng.choice(self.by_task[task])))]
            contact = pick.event.contact
        else:
            contact = shifted_contact(rng, episode_plan.event.contact, episode_plan.rel[:, 2].min() - 0.02)
        moved = moved_chunk(episode_plan, step, chunk, contact)
        if moved is None:
            return demo
        plan = plan_vector(episode_plan.event.moved(contact), episode_plan.rel[step])
        assert plan.shape == (PLAN_DIM,)
        return PlanChoice(plan, moved[0], moved[1], "other" if other else "shift")
