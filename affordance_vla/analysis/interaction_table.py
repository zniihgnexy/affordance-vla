"""The feature store of a stored interaction run: every event's blocks, controls, labels and point sets, computed once
and cached as one .npz (AFFO-32). Built from `rc365_interaction_io.list_events`; used by the check and encoder scripts.

Only events whose five moments all exist (the episode has t0-20 .. t0+20) are kept; the count dropped is returned.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affordance_vla.analysis.interaction_checks import Table
from affordance_vla.plan import rc365_interaction as ia
from affordance_vla.plan import rc365_interaction_features as feat
from affordance_vla.plan import rc365_interaction_labels as lab
from affordance_vla.plan.rc365_interaction_io import Event, list_events

APPROACH = (0, 1)  # moments t0-20 and t0-10
_STATE: dict = {}


def _init(extract_folder: str, groups: dict | None = None, object_frame: bool = False) -> None:
    _STATE["items"] = lab.mug_items(Path(extract_folder))
    _STATE["groups"], _STATE["object_frame"] = groups, object_frame


def _one(args: tuple[Event, tuple[float, ...], int, int]) -> dict | None:
    event, radii, cells, count = args
    arrays = event.load()
    if not arrays["moment_valid"].all():
        return None
    meta = event.meta
    label = lab.label_event(event, arrays, _STATE["items"], _STATE["groups"], _STATE["object_frame"])
    row: dict = {
        "name": event.name,
        "action": label.action,
        "kitchen": label.kitchen,
        "instance": label.instance or "",
        "split": label.split,
        "kind": label.kind,
        "closing": np.full(3, np.nan) if label.closing is None else label.closing,
        "motion": np.full(3, np.nan) if label.motion is None else label.motion,
        "plan_base": feat.plan_features(arrays, meta, "base"),
        "plan_target": feat.plan_features(arrays, meta, "target"),
    }
    for k in range(5):
        row[f"s5_full_{k}"] = feat.motion_features(arrays, meta, k, True)
        row[f"s5_back_{k}"] = feat.motion_features(arrays, meta, k, False)
        for r in radii:
            for name, value in feat.block_features(arrays, k, r, cells).items():
                row[f"{name}_r{int(round(r * 100)):02d}_{k}"] = value
            row[f"pset_r{int(round(r * 100)):02d}_{k}"] = ia.point_set(feat.moment_of(arrays, k), r, count)
    for k in APPROACH:
        row[f"plan_app_{k}"] = feat.approach_plan_features(arrays, meta, k)
        target = feat.prediction_targets(arrays, meta, k)
        row[f"target_closing_{k}"] = target["closing"]
        row[f"target_motion_{k}"] = np.full(3, np.nan) if target["motion"] is None else target["motion"]
    return row


@dataclass(frozen=True)
class Store:
    """Arrays over events (first axis), keyed by name; see `_one` for the keys."""

    data: dict[str, np.ndarray]
    dropped: int

    def __len__(self) -> int:
        return len(self.data["name"])

    def table(self, radius: float, k: int, mask: np.ndarray | None = None, s5: str = "full") -> Table:
        """Blocks of moment k at `radius`: s1..s4, s5 (`'full'`: with the motion before and after; `'back'`: only the
        motion before the moment), and the plan-only controls `plan_base`, `plan_target`."""
        tag = f"r{int(round(radius * 100)):02d}_{k}"
        blocks = {f"s{i}": self.data[f"s{i}_{tag}"] for i in range(1, 5)}
        blocks["s5"] = self.data[f"s5_{s5}_{k}"]
        blocks["plan_base"], blocks["plan_target"] = self.data["plan_base"], self.data["plan_target"]
        for key in ("plan_app_0", "plan_app_1"):
            blocks[key] = self.data[key]
        table = Table(
            blocks,
            self.data["action"],
            self.data["kitchen"],
            self.data["instance"],
            self.data["split"],
            self.data["closing"],
            self.data["motion"],
        )
        return table if mask is None else table.rows(mask)

    def point_sets(self, radius: float, k: int) -> np.ndarray:
        return self.data[f"pset_r{int(round(radius * 100)):02d}_{k}"]


def build_store(
    folder: Path | list[Path],
    extract_folder: Path,
    radii: tuple[float, ...],
    cells: int,
    count: int,
    workers: int,
    kinds: list[str] | None = None,
    groups: dict | None = None,
    object_frame: bool = False,
) -> Store:
    """`folder`: one stored run or several; `kinds`, `groups`, `object_frame`: see `list_events` and `label_event`."""
    events = list_events(folder, kinds)
    jobs = [(e, tuple(radii), cells, count) for e in events]
    with mp.get_context("spawn").Pool(workers, _init, (str(extract_folder), groups, object_frame)) as pool:
        rows = [r for r in pool.imap(_one, jobs, chunksize=8) if r is not None]
    data = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    return Store(data, len(events) - len(rows))


def save_store(path: Path, store: Store) -> None:
    np.savez_compressed(path, dropped=store.dropped, **store.data)


def load_store(path: Path) -> Store:
    with np.load(path) as z:
        return Store({k: z[k] for k in z.files if k != "dropped"}, int(z["dropped"]))
