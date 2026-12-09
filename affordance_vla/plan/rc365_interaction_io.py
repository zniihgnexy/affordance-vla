"""Which events the descriptor is computed for, how one is stored, and the labels of an event (AFFO-32).

An event comes from the extraction of AFFO-15 (`scripts/data/rc365_extract.py`): a lifted grasp of a mug, cup or bowl
(the first one per object and episode) or the first touch of a part (handle or knob) in a part task. A stored event
is one `.npz` per event: for moment k (0..4, offsets -20, -10, 0, +10, +20 steps) the arrays `m<k>_<name>` of
`rc365_interaction.py`, `moment_valid`, the window's `track_<name>` arrays, and `meta`, a JSON string with the
event's task, split, episode, step, kitchen, object or part, category and instance.
Only numpy is used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OFFSETS = (-20, -10, 0, 10, 20)
PART_TASKS = {"OpenDrawer": "drawer", "OpenCabinet": "door", "TurnOffStove": "knob", "TurnOnSinkFaucet": "faucet"}
MIN_LIFT_M = 0.03


def event_name(split: str, task: str, episode: int, index: int) -> str:
    return f"{split}_{task}_{episode:04d}_{index}"


def select_events(results: list[dict], min_lift: float = MIN_LIFT_M) -> list[dict]:
    """The events to replay, one dict each: the result's task, split and episode plus the event record. An object
    grasp is the first event of its (episode, object) that lifts the object by `min_lift`; a part touch is the
    episode's one event."""
    chosen = []
    for result in results:
        seen = set()
        for e in result["events"]:
            if e["kind"] == "object":
                if e["lift_m"] < min_lift or e["object"] in seen:
                    continue
                seen.add(e["object"])
            chosen.append({"task": result["task"], "split": result["split"], "episode": result["episode"], **e})
    return chosen


@dataclass(frozen=True)
class Event:
    name: str
    meta: dict
    path: Path

    def load(self) -> dict:
        with np.load(self.path) as data:
            return {key: data[key] for key in data.files if key != "meta"}


def save_event(path: Path, arrays: dict, meta: dict) -> None:
    """Write one event (temp file then rename, so a resumed run never sees half a file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    tmp.rename(path)


def list_events(folder: Path | list[Path], kinds: list[str] | None = None) -> list[Event]:
    """Every stored event of a run (or of several runs, one after the other), in file-name order (a name already
    seen is skipped); `kinds` keeps the events of these kinds ('object', 'part') only."""
    found, seen = [], set()
    for one in folder if isinstance(folder, (list, tuple)) else [folder]:
        for path in sorted((Path(one) / "events").glob("*.npz")):
            if path.stem in seen:  # the same (split, task, episode, index) in two runs: the first run's file counts
                continue
            seen.add(path.stem)
            with np.load(path) as data:
                meta = json.loads(str(data["meta"]))
            if kinds is None or meta["kind"] in kinds:
                found.append(Event(path.stem, meta, path))
    return found


def action_type(meta: dict, handle_grasp: bool | None = None, groups: dict[str, str] | None = None) -> str:
    """The action type of an event: a part task's part ('drawer', 'door', 'knob', 'faucet'), or the grasp of a mug
    at its handle ('mug_handle') or body ('mug_body'), or of another object ('other_object'). With `groups`
    ({category: group}, AFFO-36) another object's type is the group of its category."""
    if meta["kind"] == "part":
        return PART_TASKS[meta["task"]]
    if meta["category"] != "mug":
        return "other_object" if groups is None else groups.get(meta["category"], "other_object")
    if handle_grasp is None:
        raise ValueError("a mug grasp needs handle_grasp (see mug_handle_flags)")
    return "mug_handle" if handle_grasp else "mug_body"


def kitchen_id(ep_meta: dict) -> str:
    return f"{ep_meta['layout_id']}-{ep_meta['style_id']}"
