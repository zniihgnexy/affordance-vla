"""The plan of RoboCasa365 (AFFO-20): a 21-number vector about the NEXT interaction event, in the robot base frame.

One event per demonstration: the first held grasp of the manipulated object (pick-and-place tasks), or the first touch
of the part (drawer / door handle, stove knob, faucet handle). After the event there is no plan (all zeros). Everything
is in the frame the policy's own state uses: x, y, z of the robot base, with the gripper position given relative to
the base (`observation.state[7:10]` of the lerobot data); one full-scale translation action moves it about
`MOTION_SCALE_M` (measured, see `docs/vla/2026-12-02_VLA_branch_第1步_服从计划.md`).

Layout (`PLAN_DIM` = 21), every vector in the base frame:

| slice | name | meaning |
| --- | --- | --- |
| 0:3 | `reach_far` | (contact - gripper) / 10 cm |
| 3:6 | `reach_near` | tanh((contact - gripper) / 2 cm): resolves the last centimetres, saturates beyond |
| 6:9 | `approach` | unit direction the gripper moved over the 10 steps before the event (0 if it hardly moved) |
| 9:12 | `closing` | unit closing line of the fingers (undirected: sign fixed so the largest component is > 0) |
| 12:15 | `motion` | unit direction the part moves at the contact (slide: joint axis; hinge: tangent); 0 for a grasp |
| 15:18 | `turn` | hinge only: sign x joint axis, which way about which axis (a knob); 0 otherwise |
| 18:21 | `kind` | one-hot: grasp, slide (drawer), hinge (door, knob, faucet); all 0 = no plan |

Only numpy is used, so the simulator and the training environments can import this.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PLAN_DIM = 21
FAR_SCALE_M = 0.10
NEAR_SCALE_M = 0.02
KINDS = ("grasp", "slide", "hinge")
APPROACH_STEPS = 10
MIN_APPROACH_M = 0.005
MOTION_SCALE_M = 0.0108  # base-frame gripper displacement per unit of a translation action (measured, 14.5k steps)
SLICES = {"reach_far": slice(0, 3), "reach_near": slice(3, 6), "approach": slice(6, 9), "closing": slice(9, 12),
          "motion": slice(12, 15), "turn": slice(15, 18), "kind": slice(18, 21)}


def keep_mask(keep: "list[str] | tuple[str, ...] | None") -> np.ndarray | None:
    """(PLAN_DIM,) 0/1 mask that keeps the named slices of a plan vector and zeroes the others (AFFO-59, S3-1).

    `keep` is a list of `SLICES` names (the config key `framework.plan.keep`); None means every slice is kept and gives
    None, so a run without the key is exactly the run before the key existed. Unknown or repeated names are an error.
    """
    if keep is None:
        return None
    names = list(keep)
    unknown = [name for name in names if name not in SLICES]
    if unknown or len(set(names)) != len(names):
        raise ValueError(f"plan.keep must list distinct names from {list(SLICES)}, got {names}")
    mask = np.zeros(PLAN_DIM, dtype=np.float32)
    for name in names:
        mask[SLICES[name]] = 1.0
    return mask


def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    """(3, 3) rotation matrix of a unit quaternion given as (x, y, z, w) (robosuite / the lerobot state)."""
    x, y, z, w = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def unit(vector: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    """The vector scaled to length 1; zeros when it is shorter than `floor`."""
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > floor else np.zeros(3)


def canonical_line(direction: np.ndarray) -> np.ndarray:
    """A direction standing for an undirected line: the sign is fixed so that the largest component is positive."""
    direction = unit(direction)
    return direction if direction[np.argmax(np.abs(direction))] >= 0 else -direction


@dataclass(frozen=True)
class PlanEvent:
    """What a plan points at, in the base frame (fixed for a demonstration; the gripper position changes per step)."""

    kind: str  # one of KINDS
    contact: np.ndarray  # (3,) gripper position at the event
    approach: np.ndarray  # (3,)
    closing: np.ndarray  # (3,)
    motion: np.ndarray  # (3,)
    turn: np.ndarray  # (3,)

    def moved(self, contact: np.ndarray, approach: np.ndarray | None = None) -> "PlanEvent":
        """The same event somewhere else (a counterfactual plan); other fields as before unless given."""
        return PlanEvent(self.kind, np.asarray(contact, dtype=float), self.approach if approach is None else approach,
                         self.closing, self.motion, self.turn)


def no_plan() -> np.ndarray:
    return np.zeros(PLAN_DIM, dtype=np.float32)


def plan_vector(event: PlanEvent, gripper: np.ndarray) -> np.ndarray:
    """(PLAN_DIM,) plan input for a gripper at `gripper` (base frame, metres)."""
    reach = np.asarray(event.contact, dtype=float) - np.asarray(gripper, dtype=float)
    kind = np.zeros(len(KINDS))
    kind[KINDS.index(event.kind)] = 1.0
    return np.concatenate([reach / FAR_SCALE_M, np.tanh(reach / NEAR_SCALE_M), event.approach, event.closing,
                           event.motion, event.turn, kind]).astype(np.float32)


def plan_contact(plan: np.ndarray, gripper: np.ndarray) -> np.ndarray | None:
    """The contact a plan vector points at from `gripper`; None when it is no plan (the inverse of `plan_vector`)."""
    plan = np.asarray(plan, dtype=float).reshape(-1)
    if plan.shape != (PLAN_DIM,):
        raise ValueError(f"a plan has {PLAN_DIM} numbers, got {plan.shape[0]}")
    return None if not plan[SLICES["kind"]].any() else np.asarray(gripper, dtype=float) + FAR_SCALE_M * plan[:3]


def approach_direction(gripper_path: np.ndarray, event_step: int) -> np.ndarray:
    """Unit direction of the gripper's motion over the APPROACH_STEPS before the event (zeros if it moved < 5 mm)."""
    start = max(0, event_step - APPROACH_STEPS)
    delta = gripper_path[event_step] - gripper_path[start]
    return unit(delta) if np.linalg.norm(delta) >= MIN_APPROACH_M else np.zeros(3)


def episode_plans(event: PlanEvent, event_step: int, gripper_path: np.ndarray) -> np.ndarray:
    """(T, PLAN_DIM) the plan at every step of an episode: the event's up to and including its step, none after."""
    plans = np.zeros((len(gripper_path), PLAN_DIM), dtype=np.float32)
    for step in range(min(event_step + 1, len(gripper_path))):
        plans[step] = plan_vector(event, gripper_path[step])
    return plans
