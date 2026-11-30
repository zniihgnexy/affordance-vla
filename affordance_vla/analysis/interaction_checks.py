"""Retrieval and prediction checks of the interaction descriptor (AFFO-32): numpy and torch, no sklearn.

A `Table` holds, per stored event, the feature blocks, the plan-only controls, the labels and the groups. Features of
several blocks are put together by `assemble`: each block is standardised with the mean and standard deviation of the
gallery (the events the descriptor is compared with, never the queries) and divided by sqrt(its length), so every
block weighs the same.

- `retrieval`: 1-nearest-neighbour accuracy of the action type (overall, and averaged over the types), and the angle
  between the neighbour's and the true closing line and post-contact motion (target-frame labels).
- `leave_group_out`: every group (a kitchen) in turn is the query set, the rest of the events is the gallery.
- `class_ratio`: mean distance within an action type over mean distance between types, over pairs from different groups.
- `predict_*`: from an approach moment's features to the closing line and the motion direction at t0 and to the
  action type, by kNN, ridge regression or a small MLP, trained on one set of events and tested on another.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_STD = 1e-6


def line_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between two lines (the sign of a vector does not matter), degrees, row by row."""
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(axis=-1)), 0, 1)))


def vector_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=-1), -1, 1)))


@dataclass(frozen=True)
class Table:
    """Per event (row): feature blocks {name: (n, d)}, action type, kitchen, instance (or ''), split, and the
    target-frame labels (n, 3) with NaN rows where a label is unset."""

    blocks: dict[str, np.ndarray]
    action: np.ndarray
    kitchen: np.ndarray
    instance: np.ndarray
    split: np.ndarray
    closing: np.ndarray
    motion: np.ndarray

    def rows(self, index: np.ndarray) -> Table:
        """The events picked by a boolean mask or an integer index (in that order)."""
        return Table(
            {k: v[index] for k, v in self.blocks.items()},
            self.action[index],
            self.kitchen[index],
            self.instance[index],
            self.split[index],
            self.closing[index],
            self.motion[index],
        )

    def __len__(self) -> int:
        return len(self.action)


def standardiser(gallery: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, std = gallery.mean(axis=0), gallery.std(axis=0)
    return mean, np.where(std < MIN_STD, 1.0, std)


def assemble(names: list[str], gallery: dict[str, np.ndarray], query: dict[str, np.ndarray]):
    """(gallery matrix, query matrix) of the named blocks, each standardised by the gallery and weighed 1/sqrt(len)."""
    g_parts, q_parts = [], []
    for name in names:
        mean, std = standardiser(gallery[name])
        weight = 1.0 / np.sqrt(gallery[name].shape[1])
        g_parts.append((gallery[name] - mean) / std * weight)
        q_parts.append((query[name] - mean) / std * weight)
    return np.concatenate(g_parts, axis=1), np.concatenate(q_parts, axis=1)


def pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    sq = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(sq, 0))


def nearest(gallery: np.ndarray, query: np.ndarray) -> np.ndarray:
    return pairwise(query, gallery).argmin(axis=1)


def summarise_retrieval(table_q: Table, table_g: Table, hit: np.ndarray) -> dict:
    """Accuracy, per-type accuracy and angle errors of neighbours `hit` (index into the gallery for every query)."""
    truth, got = table_q.action, table_g.action[hit]
    types = sorted(set(truth))
    per_type = {t: float((got[truth == t] == t).mean()) for t in types}
    out = {
        "n": int(len(truth)),
        "accuracy": float((got == truth).mean()),
        "balanced_accuracy": float(np.mean(list(per_type.values()))),
        "per_type": per_type,
    }
    for name, true, pred, angle in (
        ("closing", table_q.closing, table_g.closing[hit], line_angle_deg),
        ("motion", table_q.motion, table_g.motion[hit], vector_angle_deg),
    ):
        ok = np.isfinite(true).all(axis=1) & np.isfinite(pred).all(axis=1)
        err = angle(true[ok], pred[ok])
        out[name] = {"n": int(ok.sum()), "median_deg": _stat(err, np.median), "mean_deg": _stat(err, np.mean)}
    return out


def _stat(values: np.ndarray, fn) -> float | None:
    return float(fn(values)) if len(values) else None


def retrieval(gallery: Table, query: Table, names: list[str]) -> dict:
    g, q = assemble(names, gallery.blocks, query.blocks)
    return summarise_retrieval(query, gallery, nearest(g, q))


def leave_group_out(table: Table, names: list[str], groups: np.ndarray | None = None) -> dict:
    """Each group (default: kitchen) is the query set in turn; its events are removed from the gallery."""
    groups = table.kitchen if groups is None else groups
    hits_g, rows_q = [], []
    for group in sorted(set(groups)):
        mask = groups == group
        g, q = assemble(names, table.rows(~mask).blocks, table.rows(mask).blocks)
        rows_q.append(np.flatnonzero(mask))
        hits_g.append(np.flatnonzero(~mask)[nearest(g, q)])
    order = np.concatenate(rows_q)
    return summarise_retrieval(table.rows(order), table, np.concatenate(hits_g))


def class_ratio(table: Table, names: list[str], groups: np.ndarray | None = None) -> dict:
    """Mean distance of same-type pairs from different groups over mean distance of different-type pairs (smaller is
    better; 1 means the descriptor does not separate the types). Standardised by all events (no labels used)."""
    groups = table.kitchen if groups is None else groups
    g, _ = assemble(names, table.blocks, table.blocks)
    dist = pairwise(g, g)
    same_type = table.action[:, None] == table.action[None]
    other_group = groups[:, None] != groups[None]
    upper = np.triu(np.ones_like(dist, dtype=bool), 1)
    within, between = dist[same_type & other_group & upper], dist[~same_type & upper]
    return {
        "within": float(within.mean()),
        "between": float(between.mean()),
        "ratio": float(within.mean() / between.mean()),
    }
