"""A learned map's record -> the 21-number plan of AFFO-20, with every frame change explicit (AFFO-60, S3-2; numpy
only).

Three frames meet and each point or direction carries the name of the one it is in:

- `S2_1_FRAME`: the frame of the map heads: the pose of the robot's base body (`mobilebase0_base`) at the moment the
  views were rendered; the cameras are rigid on it, so the heads' cameras and every decoded record are in it;
- `Q7_FRAME`: the robot base frame of the policy and of AFFO-20's plans (`state.base_position`, `state.base_rotation`
  of the observation, which moves with the robot); it differs from the first by a fixed offset (0.7 m in z) and by
  whatever the robot has moved since;
- the world, which both are posed in.

A map is read once, at the start of an episode, so its contact is kept in the world and put into the base frame of
the current observation at every policy query (the base may have moved). A `FramePose` refuses points that are not in
its frame, so a point is never taken for another frame's (the error AFFO-57's first round made).

What the plan takes from the map: the contact, the approach direction and the closing line. What it takes from the
simulator's truth because a map does not hold it: `kind`, `motion`, `turn` (a hinge's axis is not in a map, S1-1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance_vla.plan.rc365_plan import PlanEvent, canonical_line, no_plan, plan_vector, quat_to_mat, unit
from affordance_vla.viz.framed import Q7_FRAME, S2_1_FRAME

WORLD = "world"
GT_FIELDS = ("kind", "motion", "turn")  # the plan's fields that come from the simulator, not from the map
MAP_FIELDS = ("reach_far", "reach_near", "approach", "closing")  # the ones that come from the map


@dataclass(frozen=True)
class Framed:
    """Numbers in a named frame: a point (`direction` False) or a direction (True: only rotated)."""

    frame: str
    xyz: np.ndarray
    direction: bool = False


@dataclass(frozen=True)
class FramePose:
    """Where a frame is in the world: world = R @ local + t."""

    frame: str
    R: np.ndarray
    t: np.ndarray

    def to_world(self, v: Framed) -> Framed:
        if v.frame != self.frame:
            raise ValueError(f"values are in frame {v.frame!r}, this pose is of frame {self.frame!r}")
        out = np.asarray(v.xyz, float) @ self.R.T
        return Framed(WORLD, out if v.direction else out + self.t, v.direction)

    def from_world(self, v: Framed) -> Framed:
        if v.frame != WORLD:
            raise ValueError(f"values are in frame {v.frame!r}, not in the world")
        xyz = np.asarray(v.xyz, float)
        return Framed(self.frame, (xyz if v.direction else xyz - self.t) @ self.R, v.direction)


def q7_pose(obs) -> FramePose:
    """The policy's base frame at an observation of the RoboCasa365 gym environment."""
    return FramePose(Q7_FRAME, quat_to_mat(obs["state.base_rotation"]), np.asarray(obs["state.base_position"], float))


def s2_1_pose(rotation: np.ndarray, position: np.ndarray) -> FramePose:
    """The heads' frame: the base body's pose (`rc365_afford_labels.base_pose(env)`) when the views were rendered."""
    return FramePose(S2_1_FRAME, np.asarray(rotation, float), np.asarray(position, float))


@dataclass(frozen=True)
class MapPlan:
    """What a decoded record says, in the world (it does not move with the robot)."""

    contact: np.ndarray
    approach: np.ndarray
    closing: np.ndarray


def map_plan_from_record(record, pose: FramePose) -> MapPlan:
    """The selected grasp of an `interaction_record/v1` made by the heads (its frame stamped in `meta["frame_tag"]`)."""
    tag = record.meta.get("frame_tag")
    if tag != pose.frame:
        raise ValueError(f"the record is in frame {tag!r}, the pose given is of {pose.frame!r}")
    g = record.grasp(record.selected) if record.selected else record.grasps[0]
    return MapPlan(
        pose.to_world(Framed(pose.frame, np.asarray(g.point, float))).xyz,
        pose.to_world(Framed(pose.frame, np.asarray(g.approach, float), True)).xyz,
        pose.to_world(Framed(pose.frame, np.asarray(g.closing, float), True)).xyz,
    )


def plan_from_map(
    mp: MapPlan | None, obs, truth: PlanEvent, gripper_rel: np.ndarray, pose: FramePose | None = None
) -> np.ndarray:
    """The plan vector for the gripper now: the map's contact, approach and closing in the base frame of `obs`, the
    simulator's `kind`, `motion`, `turn` (`truth`, in the same base frame); no plan (zeros) if the map found nothing."""
    if mp is None:
        return no_plan()
    pose = pose or q7_pose(obs)
    world = lambda x, d: pose.from_world(Framed(WORLD, x, d)).xyz  # noqa: E731
    event = PlanEvent(
        truth.kind,
        world(mp.contact, False),
        unit(world(mp.approach, True)),
        canonical_line(world(mp.closing, True)),
        truth.motion,
        truth.turn,
    )
    return plan_vector(event, gripper_rel)
