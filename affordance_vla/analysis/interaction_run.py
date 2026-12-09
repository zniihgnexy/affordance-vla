"""Checks 1-3 of the interaction descriptor on a feature store (AFFO-32), as functions of a `Table`, so the same
code scores the hand-built blocks and the embeddings of the learned encoder.

1. `check_loko`: leave one kitchen out inside the pretrain events: nearest-neighbour retrieval of the action type,
   the class-distance ratio, and the angle errors of the neighbour's closing line and motion.
2. `check_transfer`: the gallery is the pretrain events, the queries the target events (instances or kitchens the
   gallery never saw).
3. `check_predict`: from an approach moment to the closing line and the motion direction at t0 and to the action
   type; fitted on pretrain events, scored on target events; with controls that know only the plan.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.analysis import interaction_checks as chk
from affordance_vla.analysis import interaction_predict as pred


def wilson(hits: float, n: int, z: float = 1.96) -> list[float]:
    """Wilson interval of a proportion (events of one kitchen are not independent: the interval is optimistic)."""
    if n == 0:
        return [float("nan")] * 2
    p, d = hits / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(centre - half), float(centre + half)]


def with_interval(summary: dict) -> dict:
    return {**summary, "accuracy_ci95": wilson(summary["accuracy"] * summary["n"], summary["n"])}


def majority_rate(table: chk.Table) -> float:
    _, counts = np.unique(table.action, return_counts=True)
    return float(counts.max() / counts.sum())


def check_loko(table: chk.Table, sets: dict[str, list[str]]) -> dict:
    """Leave-one-kitchen-out retrieval over the events of `table` (pretrain events of one family)."""
    out = {"n": len(table), "kitchens": len(set(table.kitchen)), "majority_rate": majority_rate(table), "sets": {}}
    for name, blocks in sets.items():
        result = with_interval(chk.leave_group_out(table, blocks))
        result["class_ratio"] = chk.class_ratio(table, blocks)
        out["sets"][name] = result
    return out


def check_transfer(gallery: chk.Table, query: chk.Table, sets: dict[str, list[str]]) -> dict:
    out = {
        "gallery": len(gallery),
        "query": len(query),
        "majority_rate": majority_rate(query),
        "shared_kitchens": int(len(set(gallery.kitchen) & set(query.kitchen))),
        "shared_instances": int(len((set(gallery.instance) & set(query.instance)) - {""})),
        "sets": {},
    }
    for name, blocks in sets.items():
        out["sets"][name] = with_interval(chk.retrieval(gallery, query, blocks))
    return out


def _predict_one(method: str, kind: str, gx, gy, groups, qx, seeds: int = 3):
    """Predictions of one method; an MLP is run for `seeds` seeds, the other methods are deterministic."""
    fn = pred.predict_directions if kind == "vector" else pred.predict_classes
    return [fn(method, gx, gy, groups, qx, seed) for seed in range(seeds if method == "mlp" else 1)]


def check_predict(
    train: chk.Table,
    test: chk.Table,
    sets: dict[str, list[str]],
    targets: dict[str, np.ndarray],
    methods: list[str],
) -> dict:
    """Closing line and motion at t0, and action type, from the blocks of an approach moment. `targets` holds
    `closing_train`, `closing_test`, `motion_train`, `motion_test` ((n, 3), NaN = unset). Reference rows: the closing
    line unchanged from the moment's frame (1, 0, 0), the mean training motion, the commonest training type."""
    types = sorted(set(train.action))
    index = {t: i for i, t in enumerate(types)}
    ytr = np.array([index[a] for a in train.action])
    yte = np.array([index.get(a, -1) for a in test.action])
    mean_motion = np.nanmean(targets["motion_train"], axis=0)
    out = {
        "types": types,
        "reference": {
            "closing_unchanged": pred.angle_summary(
                targets["closing_test"], np.tile([1.0, 0.0, 0.0], (len(test), 1)), True
            ),
            "motion_mean_direction": pred.angle_summary(
                targets["motion_test"], np.tile(mean_motion / np.linalg.norm(mean_motion), (len(test), 1)), False
            ),
            "type_majority": float((yte == np.bincount(ytr).argmax()).mean()),
        },
        "sets": {},
    }
    for name, blocks in sets.items():
        gx, qx = chk.assemble(blocks, train.blocks, test.blocks)
        result = {}
        for method in methods:
            entry = {}
            for key, line in (("closing", True), ("motion", False)):
                ok = np.isfinite(targets[f"{key}_train"]).all(axis=1)
                runs = _predict_one(method, "vector", gx[ok], targets[f"{key}_train"][ok], train.kitchen[ok], qx)
                entry[key] = _mean_summary([pred.angle_summary(targets[f"{key}_test"], r, line) for r in runs])
            runs = _predict_one(method, "class", gx, ytr, train.kitchen, qx)
            accs = [float((r == yte).mean()) for r in runs]
            entry["type_accuracy"] = float(np.mean(accs))
            result[method] = entry
        out["sets"][name] = result
    return out


def _mean_summary(runs: list[dict]) -> dict:
    """Mean of each number over the runs (the seeds of an MLP); the count of rows is the same in every run."""
    out = dict(runs[0])
    for key in ("median_deg", "mean_deg", "within_15", "within_30"):
        values = [r[key] for r in runs if r[key] is not None]
        out[key] = float(np.mean(values)) if values else None
    return out
