"""Which demonstrations make the S1-1 dataset (no simulator): read the extraction results and pick evenly spaced events.

Parts: per task and bundle split, `part_per_task_split` episodes spread over the sorted (layout, episode) list.
Objects: per (bundle split, category), `object_per_category_split` lifted grasps of the manipulated object, spread over
the sorted (layout, task, episode) list. Deterministic: no random numbers.
"""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


def evenly(items: list, count: int) -> list:
    """`count` items spread over the (already sorted) list; all of them if there are not more than `count`."""
    if len(items) <= count:
        return list(items)
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, count).round()]


@lru_cache(maxsize=None)
def _lerobot_dir(ds_root: str, split: str, task: str) -> Path:
    return sorted(Path(ds_root).glob(f"v1.0/{split}/*/{task}/*/lerobot"))[-1]


def _meta(ds_root: Path, split: str, task: str, ep: int) -> dict:
    return json.loads((_lerobot_dir(str(ds_root), split, task) / f"extras/episode_{ep:06d}/ep_meta.json").read_text())


def _layout(ds_root, split, task, ep) -> int:
    return int(_meta(ds_root, split, task, ep)["layout_id"])


def select_parts(events_dir: Path, ds_root: Path, tasks, splits, per: int) -> list[dict]:
    items = []
    for task in tasks:
        for split in splits:
            found = []
            for f in sorted(Path(events_dir).glob(f"episodes/{split}_{task}_*.json")):
                r = json.loads(f.read_text())
                if r["events"] and r["events"][0]["kind"] == "part" and r["events"][0].get("joint"):
                    found.append((_layout(ds_root, split, task, r["episode"]), r["episode"], r))
            found.sort(key=lambda t: t[:2])
            items += [
                {"task": task, "split": split, "episode": ep, "layout_id": lay, "event": r["events"][0]}
                for lay, ep, r in evenly(found, per)
            ]
    return items


def select_objects(events_dir: Path, ds_root: Path, splits, per: int, min_lift: float) -> list[dict]:
    by_cat: dict[tuple[str, str], list] = defaultdict(list)
    for f in sorted(Path(events_dir).glob("episodes/*.json")):
        r = json.loads(f.read_text())
        if r["split"] not in splits:
            continue
        for e in r["events"]:
            if e["kind"] == "object" and e["lift_m"] >= min_lift:
                by_cat[(r["split"], e["category"])].append((r["task"], r["episode"], e, r))
                break  # the first lifted grasp of the episode
    items = []
    for (split, cat), found in sorted(by_cat.items()):
        keyed = sorted(((_layout(ds_root, split, t, ep), t, ep, e, r) for t, ep, e, r in found), key=lambda x: x[:3])
        for lay, task, ep, e, r in evenly(keyed, per):
            items.append(
                {
                    "task": task,
                    "split": split,
                    "episode": ep,
                    "layout_id": lay,
                    "event": e,
                    "instance": e["instance"],
                    "category": cat,
                }
            )
    return items
