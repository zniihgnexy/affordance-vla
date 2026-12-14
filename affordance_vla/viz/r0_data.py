"""R0 review: the data bundle of the 80 episodes and what every page derives from it (numpy; no NAS, simulator or GPU).

Layout (`scripts/report/r0_make_bundle.py`): `index.json` (table, selection, head and run records), `consistency.json`
(the recomputed maps against the saved plans) and `episodes/<id>/` with `frames.npz`, `maps.npz`, `plan.json.gz`,
`pred.json.gz` / `true.json.gz` (the episode rows of the two runs; gzip, plain `.json` is read too) and, for the episodes with states, `traj_map.npz` /
`traj_true.npz` (gripper world position and base pose per step). Frames: the heads' frame `s2_1_scene` (cameras, map
points, record) and the world; the true contact and plan are given in the world and the policy's base frame (`q7`).
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from affordance_vla.affordance.record import Record
from affordance_vla.affordance.schema import Camera, ViewMap
from affordance_vla.plan.rc365_plan import SLICES
from affordance_vla.viz.r0_maps import cameras_of, view_maps

CONTACT_OK_CM, CONTACT_FAR_CM = 3.0, 10.0  # <= 3: hit; 3-10: position off; > 10: wrong target (review standard, C)
PLAN_SOURCE = {
    "reach_far": "map",
    "reach_near": "map",
    "approach": "map",
    "closing": "map",
    "motion": "sim (GT)",
    "turn": "sim (GT)",
    "kind": "sim (GT)",
}


def read_json(path: Path):
    """`path` as JSON; the bundle keeps the per-episode files gzipped (`<name>.json.gz`), a plain `<name>.json` is read too."""
    gz = path.with_name(path.name + ".gz")
    return json.loads(gzip.decompress(gz.read_bytes())) if gz.exists() else json.loads(path.read_text())


def line_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two undirected lines (0-90 degrees)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = abs(float(a @ b)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, 0, 1))))


def vector_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two directions (0-180 degrees)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def hit_class(error_cm: float | None) -> str:
    """The colour class of a selected contact: hit (<= 3 cm), position off (3-10), wrong target (> 10)."""
    if error_cm is None:
        return "nothing decoded"
    return "hit" if error_cm <= CONTACT_OK_CM else "position off" if error_cm <= CONTACT_FAR_CM else "wrong target"


@dataclass
class Episode:
    root: Path
    row: dict  # the table row (id, task, seed, group, classes, ...)

    @property
    def id(self) -> str:
        return self.row["id"]

    @cached_property
    def frames(self) -> dict:
        return {k: v for k, v in np.load(self.root / "frames.npz").items()}

    @cached_property
    def maps(self) -> dict | None:
        f = self.root / "maps.npz"
        return {k: v.astype(np.float32) for k, v in np.load(f).items()} if f.exists() else None

    @property
    def no_map_reason(self) -> str:
        """Why the dense map of this episode is not drawn (the page says it where the map would be)."""
        c = self.row.get("map_check")
        if c is None:
            return "the dense map of this episode start was not stored"
        if c["same_count"] and c["same_chosen"]:
            return f"the recomputed map does not match the saved plan: selected contact {c['chosen_point_diff_mm']:.1f} mm off (limit 1 mm)"
        return (
            f"the recomputed map does not match the saved plan: {c['n_candidates']} candidates against {c['n_saved']} saved"
            if not c["same_count"]
            else "the recomputed map does not match the saved plan: another candidate is selected"
        )

    @cached_property
    def plan(self) -> dict:
        return read_json(self.root / "plan.json")

    @cached_property
    def pred(self) -> dict:
        return read_json(self.root / "pred.json")

    @cached_property
    def true(self) -> dict:
        return read_json(self.root / "true.json")

    @cached_property
    def rgb(self) -> np.ndarray:
        return self.frames["rgb"]

    @cached_property
    def depth(self) -> np.ndarray:
        return self.frames["depth"].astype(np.float32)

    @cached_property
    def cameras(self) -> list[Camera]:
        return cameras_of(self.frames)

    @cached_property
    def view_maps(self) -> list[ViewMap] | None:
        return None if self.maps is None else view_maps(self.frames, self.maps)

    @cached_property
    def lang(self) -> str:
        return str(self.frames["lang"])

    # ---- frames and truth -------------------------------------------------------------------------------------------
    def to_s21(self, xyz: np.ndarray, direction: bool = False) -> np.ndarray:
        """World -> the heads' frame (points are translated, directions only rotated)."""
        r, t = np.asarray(self.frames["s21_R"], float), np.asarray(self.frames["s21_t"], float)
        return (np.asarray(xyz, float) if direction else np.asarray(xyz, float) - t) @ r

    def to_world(self, xyz: np.ndarray, direction: bool = False) -> np.ndarray:
        r, t = np.asarray(self.frames["s21_R"], float), np.asarray(self.frames["s21_t"], float)
        return np.asarray(xyz, float) @ r.T + (0 if direction else t)

    def q7_to_s21_dir(self, d: np.ndarray) -> np.ndarray:
        return self.to_s21(np.asarray(d, float) @ np.asarray(self.frames["q7_R"], float).T, direction=True)

    @cached_property
    def truth(self) -> dict:
        """The oracle's contact, closing line, approach and motion in the heads' frame (what the map is scored against)."""
        plan = np.asarray(self.frames["gt_plan"], float)
        motion = np.asarray(plan[SLICES["motion"]], float)
        return {
            "point": self.to_s21(self.frames["gt_contact_world"]),
            "closing": self.q7_to_s21_dir(plan[SLICES["closing"]]),
            "approach": self.q7_to_s21_dir(plan[SLICES["approach"]]),
            "motion": self.q7_to_s21_dir(motion) if np.linalg.norm(motion) > 1e-6 else None,
            "kind": str(self.frames["gt_kind"]),
        }

    # ---- what the map decoded -----------------------------------------------------------------------------------------
    @cached_property
    def candidates(self) -> list[dict]:
        return self.plan["candidates"]

    @cached_property
    def chosen(self) -> int | None:
        return self.plan["chosen"]

    @cached_property
    def record(self) -> Record | None:
        return None if self.plan["record"] is None else Record.from_dict(self.plan["record"])

    @cached_property
    def selected(self) -> dict | None:
        """The selected grasp in the heads' frame: point, closing, approach, confidence, selection score."""
        if self.record is None or self.chosen is None:
            return None
        g = self.record.grasp(self.record.selected)
        cand = self.candidates[self.chosen]
        return {
            "point": np.asarray(g.point, float),
            "closing": np.asarray(g.closing, float),
            "approach": np.asarray(g.approach, float),
            "confidence": float(cand["confidence"]),
            "selection": float(cand["selection"]),
        }

    @cached_property
    def errors(self) -> dict:
        """Selected against truth: contact (cm), closing axis, approach (degrees)."""
        s, t = self.selected, self.truth
        if s is None:
            return {"contact_cm": None, "closing_deg": None, "approach_deg": None}
        return {
            "contact_cm": 100 * float(np.linalg.norm(s["point"] - t["point"])),
            "closing_deg": line_angle_deg(s["closing"], t["closing"]),
            "approach_deg": vector_angle_deg(s["approach"], t["approach"]),
        }

    def candidate_error_cm(self, k: int) -> float:
        return 100 * float(np.linalg.norm(np.asarray(self.candidates[k]["point_s21"]) - self.truth["point"]))

    @cached_property
    def correct_in_candidates(self) -> bool:
        """Is some candidate within 3 cm of the true contact (the right target is in the list)?"""
        return any(self.candidate_error_cm(k) <= CONTACT_OK_CM for k in range(len(self.candidates)))

    # ---- what was executed ---------------------------------------------------------------------------------------------
    def traj(self, plan: str) -> dict | None:
        f = self.root / f"traj_{plan}.npz"
        return {k: v for k, v in np.load(f).items()} if f.exists() else None

    def gripper_path(self, plan: str) -> tuple[np.ndarray, np.ndarray, bool]:
        """(steps (T,), world positions (T, 3), exact): the gripper at every trace step of a run, from the replayed states
        when the episode has them (exact), else from the trace relative to the base at the episode start (the base is
        assumed not to have moved: approximate)."""
        run = self.pred if plan == "map" else self.true
        trace = np.asarray(run["trace"], float)
        steps = trace[:, 0].astype(int)
        replay = self.traj(plan)
        if replay is not None:
            return steps, replay["eef"][np.minimum(steps, len(replay["eef"]) - 1)], True
        q7_r, q7_t = np.asarray(self.frames["q7_R"], float), np.asarray(self.frames["q7_t"], float)
        return steps, trace[:, 1:4] @ q7_r.T + q7_t, False

    def gripper_opening(self, plan: str) -> tuple[np.ndarray, np.ndarray]:
        trace = np.asarray((self.pred if plan == "map" else self.true)["trace"], float)
        return trace[:, 0], trace[:, 4]

    def contact_world_over_time(self, plan: str, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(contact the policy was given, true contact) in the world at each of `steps`. The true contact is the one of the
        start unless the episode kept its policy queries (then the latest query's: a drawer handle moves)."""
        gt0 = np.asarray(self.frames["gt_contact_world"], float)
        queries = self.queries(plan)
        if plan == "true":  # the plan given IS the true contact (the oracle's, which moves with a drawer handle)
            xyz = (
                np.tile(gt0, (len(steps), 1))
                if not queries
                else np.array([_latest(queries, s)["contact_world"] for s in steps], float)
            )
            return xyz, xyz
        given = np.asarray(self.pred["plan"].get("pred_contact_world") or [np.nan] * 3, float)
        if not queries:
            return np.tile(given, (len(steps), 1)), np.tile(gt0, (len(steps), 1))
        return np.tile(given, (len(steps), 1)), np.array(
            [_latest(queries, s)["contact_true_world"] for s in steps], float
        )

    def queries(self, plan: str) -> list[dict]:
        f = self.root / f"queries_{plan}.json"
        return read_json(f) if f.exists() or f.with_name(f.name + ".gz").exists() else []


def _latest(queries: list[dict], step: int) -> dict:
    before = [q for q in queries if q["step"] <= step]
    return before[-1] if before else queries[0]


class Bundle:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.index = json.loads((self.root / "index.json").read_text())
        self.table = self.index["table"]
        self.consistency = (
            json.loads((self.root / "consistency.json").read_text())
            if (self.root / "consistency.json").exists()
            else None
        )

    def episode(self, id_: str) -> Episode:
        row = next(r for r in self.table if r["id"] == id_)
        return Episode(self.root / "episodes" / id_, row)

    def episodes(self, drawn_only: bool = False) -> list[Episode]:
        rows = [r for r in self.table if r["drawn"]] if drawn_only else self.table
        return [Episode(self.root / "episodes" / r["id"], r) for r in rows]
