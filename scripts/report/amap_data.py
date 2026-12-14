"""Data side of the affordance-map report (AFFO-79): loads the slim inputs of `amap_pull.py`, nothing else.

The map is a score field on the surface of an object, in the object's own frame, with a closing axis and an approach direction at
every scored point. "Category template" = the field summed over the demonstrated grasps of 12 source mugs in a shared frame (x towards
the handle, z up, x and y in body radii, z in body heights). "Carried" = the template laid on another object by nearest template
point. All vectors are unit vectors; points of the real scenes are in metres in the robot base frame.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # `affordance_vla` (the rim template of section 9) is imported by the added sections
MEDIA = ROOT / "report/media/affordance_map_report"
INPUTS = MEDIA / "inputs"
HIT_CM, WRONG_CM = 3.0, 10.0  # the registered classes of EXPERIMENTS.md section 28: hit <= 3 cm, offset, wrong > 10 cm or no answer
MAX_DISTANCE = 0.15  # category units: farther surface points score 0 when a template is carried


@dataclass(frozen=True)
class Template:
    points: np.ndarray  # (N, 3) category frame
    score: np.ndarray  # (N,) in [0, 1]
    closing: np.ndarray  # (N, 3) closing line (sign meaningless)
    approach: np.ndarray  # (N, 3) palm to fingertips
    meta: dict


def load_template() -> Template:
    z = np.load(INPUTS / "template_mug_handle.npz", allow_pickle=True)
    return Template(z["points"], z["score"], z["closing"], z["approach"], json.loads(str(z["meta"])))


def template_peak(t: Template, radius: float = 0.12) -> dict:
    """The template's highest point and the score-weighted closing line / approach direction around it."""
    i = int(np.argmax(t.score))
    near = np.linalg.norm(t.points - t.points[i], axis=1) <= radius
    w = t.score[near]
    approach = (t.approach[near] * w[:, None]).sum(0)
    tensor = np.einsum("n,ni,nj->ij", w, t.closing[near], t.closing[near])
    closing = np.linalg.eigh(tensor)[1][:, -1]
    return {"point": t.points[i], "closing": closing, "approach": approach / np.linalg.norm(approach)}


def carry_score(t: Template, category_points: np.ndarray) -> np.ndarray:
    """The template score on points given in the category frame (nearest template point within `MAX_DISTANCE`)."""
    from scipy.spatial import cKDTree

    dist, near = cKDTree(t.points).query(category_points)
    return np.where(dist <= MAX_DISTANCE, t.score[near], 0.0)


def _group(path: Path) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(path, allow_pickle=True)
    out: dict[str, dict[str, np.ndarray]] = {}
    for key in z.files:
        name, field = key.split("::")
        out.setdefault(name, {})[field] = z[key]
    return out


def load_carried() -> dict[str, dict]:
    """The five target mugs (mug_4 ... mug_9) and the stretched `tall_thin` mug: surface points, carried score, label."""
    return _group(INPUTS / "carried_surfaces.npz")


def load_counterfactuals() -> dict[str, dict]:
    return _group(INPUTS / "counterfactual_surfaces.npz")


def load_cf_records() -> dict[str, dict]:
    return json.loads((INPUTS / "counterfactual_records.json").read_text())


def load_numbers() -> dict:
    return json.loads((INPUTS / "numbers_sources.json").read_text())


def load_readouts(cell: str = "M_tall_thin") -> list[dict]:
    rows = json.loads((INPUTS / "readouts_b_geo.json").read_text())
    return sorted((r for r in rows if r["cell"] == cell), key=lambda r: r["index"])


def classify(row: dict) -> tuple[str, float | None]:
    """('hit' | 'offset' | 'wrong', error in cm); a frame without a read-out counts as wrong (no answer)."""
    if row["point"] is None:
        return "wrong", None
    err = 100 * float(np.linalg.norm(np.asarray(row["point"]) - np.asarray(row["truth"])))
    return ("hit" if err <= HIT_CM else "offset" if err <= WRONG_CM else "wrong"), err


def to_object_frame(row: dict, point: np.ndarray) -> np.ndarray:
    """A base-frame point in the object's frame (origin at the base of the body, x towards the handle, z up), metres."""
    return np.asarray(row["axes"]) @ (np.asarray(point) - np.asarray(row["origin"]))


def counts(rows: list[dict]) -> dict[str, int]:
    out = {"hit": 0, "offset": 0, "wrong": 0}
    for r in rows:
        out[classify(r)[0]] += 1
    return out


def angle_deg(a: np.ndarray, b: np.ndarray, line: bool) -> float:
    c = abs(float(np.dot(a, b))) if line else float(np.dot(a, b))
    return float(np.degrees(np.arccos(np.clip(c / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def readout_angles(rows: list[dict]) -> tuple[float, float]:
    """Median angle (deg) of the read-out closing line and approach direction against the truth record's, over the frames with an answer."""
    cl, ap = [], []
    for r in rows:
        if r["point"] is None:
            continue
        cl.append(angle_deg(np.asarray(r["closing"]), np.asarray(r["truth_closing"]), True))
        ap.append(angle_deg(np.asarray(r["approach"]), np.asarray(r["truth_approach"]), False))
    return float(np.median(cl)), float(np.median(ap))


def upright(points: np.ndarray, contact: np.ndarray, heading_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Rotation (3x3, about the vertical axis) and centre that turn an object so that its contact lies at `heading_deg` from +x of its centre."""
    centre = points[:, :2].mean(0)
    d = contact[:2] - centre
    a = np.radians(heading_deg) - np.arctan2(d[1], d[0])
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), np.array([centre[0], centre[1], 0.0])
