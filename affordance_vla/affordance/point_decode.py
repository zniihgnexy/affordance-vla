"""Per-point outputs of the point head -> `interaction_record/v1` (AFFO-72, S5-3; numpy only, deterministic).

The rule is S4-1's (`category.select_target`), applied to the head's score instead of the carried category field:
  1. candidates: points scoring at least `peak_min`, best first; a candidate suppresses points within `nms_m` of it
     (at most `max_candidates`);
  2. region of a candidate: the points with score >= `region_fraction` x its peak and within `region_radius_m` of it;
  3. contact point: the score-weighted centroid of the region, snapped to the nearest observed point;
     closing line: the dominant axis of the score-weighted sum of the region's predicted l l^T (sign meaningless);
     approach: the score-weighted mean of the region's approach, made perpendicular to the closing line;
  4. confidence: the peak score; the instruction's score of a candidate: the largest `sel` probability in its region.
The candidate with the largest instruction score is the record's selected grasp. Repeated (padded) points never count.
A frame without a candidate has no record (status `no_target`). Source of every field: `pred:pointmap`.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance.decode import Candidate
from affordance_vla.affordance.geometry import orthogonal_to
from affordance_vla.affordance.record import Record, canonical_line
from affordance_vla.affordance.schema import SYM6
from affordance_vla.affordance.templates import record_from_candidates

SOURCE = "pred:pointmap"
KIND = "affordance"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def top_line(d6: np.ndarray) -> np.ndarray:
    """Unit line of the dominant eigenvector of the sum of sym6 matrices (N, 6) -> (3,)."""
    m = np.zeros((3, 3))
    for k, (i, j) in enumerate(SYM6):
        m[i, j] = m[j, i] = d6[:, k].sum()
    return np.linalg.eigh(m)[1][:, -1]


def find_candidates(xyz: np.ndarray, score: np.ndarray, cfg: dict) -> list[int]:
    """Indices of the candidates' peak points (see the module doc)."""
    order = np.argsort(-score, kind="stable")
    alive = score >= cfg["peak_min"]
    peaks: list[int] = []
    for i in order:
        if len(peaks) >= cfg["max_candidates"] or score[i] < cfg["peak_min"]:
            break
        if not alive[i]:
            continue
        peaks.append(int(i))
        alive &= np.linalg.norm(xyz - xyz[i], axis=1) > cfg["nms_m"]
    return peaks


def decode_frame(
    out: dict, xyz: np.ndarray, pad: np.ndarray, cfg: dict
) -> tuple[list[Candidate], np.ndarray, list[dict]]:
    """Candidates, the instruction's score of each and the log, from one frame's raw outputs (numpy, (N, ...))."""
    keep = ~pad
    xyz = xyz[keep]
    score = _sigmoid(out["score"][keep].astype(np.float64))
    sel = _sigmoid(out["sel"][keep].astype(np.float64))
    d6, appr = out["dir"][keep].astype(np.float64), out["appr"][keep].astype(np.float64)
    cands, sels, log = [], [], []
    for peak in find_candidates(xyz, score, cfg):
        region = (score >= cfg["region_fraction"] * score[peak]) & (
            np.linalg.norm(xyz - xyz[peak], axis=1) <= cfg["region_radius_m"]
        )
        w = score[region]
        centroid = (xyz[region] * w[:, None]).sum(0) / w.sum()
        point = xyz[int(np.argmin(np.linalg.norm(xyz - centroid, axis=1)))]
        line = top_line(d6[region] * w[:, None])
        a = (appr[region] * w[:, None]).sum(0)
        if np.linalg.norm(a - (a @ line) * line) < 1e-6:
            continue
        a = orthogonal_to(a, line)
        cands.append(
            Candidate(KIND, 1, point, a, np.asarray(canonical_line(line)), float(score[peak]), [], {"source": SOURCE})
        )
        sels.append(float(sel[region].max()))
        log.append(
            {
                "peak": xyz[peak].tolist(),
                "peak_score": float(score[peak]),
                "region_points": int(region.sum()),
                "sel": sels[-1],
            }
        )
    return cands, np.asarray(sels), log


def frame_record(cands: list[Candidate], sel: np.ndarray, log: list[dict], meta: dict) -> Record | None:
    """The record of a frame: every candidate a grasp `c<k>`, `selected` = the largest instruction score."""
    if not cands:
        return None
    rec = record_from_candidates(cands, {}, meta | {"label_source": SOURCE})[0]
    rec.decode_log = log
    rec.provenance = {k: SOURCE for k in ("point", "closing", "approach")}
    return rec.with_selected(f"c{int(np.argmax(sel))}")


__all__ = ["decode_frame", "frame_record", "find_candidates", "top_line", "SOURCE"]
