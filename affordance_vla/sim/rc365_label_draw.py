"""Interaction labels of one RoboCasa365 demonstration as things to draw in the world (viewer and pictures), plus the
sentences that explain them. Only numpy; the drawing itself is `live_view.add_to_scene`.

The record is one event of `rc365_label_episode.process` (world-frame poses straight from the replay):

- object grasp: where the fingers took hold (grasp centre), along which line they close (gripper x axis), from which
  direction they came (gripper z axis);
- part touch: the contact point on the handle or knob and the closing line / approach as above, and where the part
  moves next *from the joint it drives* (AFFO-18): a slide joint moves along its axis, a hinge at the contact along
  the tangent; a knob (contact within MIN_LEVER_M of its axis) is described by the turn: axis and sign.

Everything drawn is simulator truth (ORACLE): it is read from the replayed demonstration, not predicted by a model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance_vla.plan.rc365_events import unit
from affordance_vla.plan.rc365_joint_labels import MIN_LEVER_M, JointTouch, joint_touches
from affordance_vla.sim.live_view import Line, Marker

ORANGE, BLUE = (0.95, 0.5, 0.1, 0.95), (0.2, 0.45, 0.95, 0.9)
GREEN, PURPLE = (0.1, 0.75, 0.3, 0.95), (0.6, 0.25, 0.8, 0.9)
CLOSING_HALF_M, ARROW_M, AXIS_HALF_M = 0.06, 0.12, 0.08


@dataclass(frozen=True)
class Drawing:
    """What to draw for one demonstration, and what to say about it."""

    kind: str  # 'object' or 'part'
    step: int  # the step at which the fingers touch
    contact: np.ndarray  # (3,) the point the label sits on
    markers: tuple[Marker, ...]
    lines: tuple[Line, ...]
    notes: dict[str, str]  # stage -> sentence ('approach', 'contact', 'motion')
    joint: str | None = None  # name of the part's joint, to read its value during the replay
    q_start: float = 0.0


def _vec(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _gripper_axes(event: dict) -> tuple[np.ndarray, np.ndarray]:
    """(closing line, approach direction) of the gripper at the touch: x and z of its site, world frame."""
    rot = _vec(event["ee_rot"]).reshape(3, 3)
    return rot[:, 0], rot[:, 2]


def _closing_and_approach(contact: np.ndarray, event: dict) -> tuple[Line, Line]:
    closing, approach = _gripper_axes(event)
    return (Line(contact - CLOSING_HALF_M * closing, contact + CLOSING_HALF_M * closing, BLUE),
            Line(contact - ARROW_M * approach, contact, ORANGE, arrow=True))


def _compass(vector: np.ndarray) -> str:
    return "(" + ", ".join(f"{x:+.2f}" for x in vector) + ")"


def object_drawing(event: dict, category: str | None = None) -> Drawing:
    contact = _vec(event["grasp_centre"])
    closing, approach = _closing_and_approach(contact, event)
    what = f"the {category}" if category else "the object"
    notes = {
        "approach": f"the gripper goes for {what}: it comes in along {_compass(unit(_gripper_axes(event)[1]))} "
                    "(orange arrow)",
        "contact": f"both fingers close on {what} (blue line = the closing line) and hold it for "
                   f"{event['hold_steps']} steps",
        "motion": f"the object rises {100 * event['lift_m']:.0f} cm while held" if event["lift_m"] > 0.01
        else "the object is held but hardly lifted",
    }
    return Drawing("object", int(event["step"]), contact, (Marker(contact, ORANGE, 0.016),), (closing, approach), notes)


def _knob_like(touch: JointTouch) -> bool:
    return touch.joint_type == "hinge" and touch.radius < MIN_LEVER_M


def part_drawing(result: dict, window: str = "end") -> Drawing | None:
    """The label of the part touch of a result with one `part` event; None if the touch has no joint record."""
    touches = joint_touches([result])
    if not touches:
        return None
    touch, event = touches[0], result["events"][0]
    closing, approach = _closing_and_approach(touch.contact, event)
    lines, name = [closing, approach], event["part"]
    sign = touch.sign(window)
    if _knob_like(touch) or touch.joint_type == "hinge" and "knob" in name:
        axis_half = AXIS_HALF_M * touch.axis
        lines.append(Line(touch.anchor - axis_half, touch.anchor + axis_half, PURPLE, 0.003))
        if sign:
            tip = touch.anchor + sign * AXIS_HALF_M * touch.axis
            lines.append(Line(tip - 0.03 * sign * touch.axis, tip, PURPLE, 0.007, arrow=True))
        motion = (f"the knob turns about the purple axis {_compass(touch.axis)}, sign {sign:+.0f} "
                  f"(joint value changes by {touch.dq[window]:+.2f}, right-hand rule about the axis)"
                  if sign else "the knob does not turn after the touch")
    else:
        direction = touch.direction(window)
        if direction is not None:
            lines.append(Line(touch.contact, touch.contact + ARROW_M * direction, GREEN, 0.007, arrow=True))
        kind = "slides along" if touch.joint_type == "slide" else "swings, at the contact, along"
        motion = (
            f"the part {kind} {_compass(direction)} (green arrow), read from joint {touch.joint}"
            if direction is not None
            else "the part does not move after the touch"
        )
    notes = {
        "approach": f"the gripper goes for {name}: it comes in along "
        f"{_compass(unit(_gripper_axes(event)[1]))} (orange arrow)",
        "contact": f"fingers touch {name} at {_compass(touch.contact)} m (orange dot); closing line in blue",
        "motion": motion,
    }
    return Drawing("part", int(event["step"]), touch.contact, (Marker(touch.contact, ORANGE, 0.016),), tuple(lines),
                   notes, touch.joint, float(event["q_start"]))


def drawing_from_result(result: dict, window: str = "end") -> Drawing | None:
    """The drawing of an episode result (`rc365_label_episode.process`), or None when no event was found."""
    if not result["events"]:
        return None
    event = result["events"][0]
    if event["kind"] == "part":
        return part_drawing(result, window)
    objects = result.get("objects", {})
    return object_drawing(event, objects.get(event["object"], {}).get("category"))
