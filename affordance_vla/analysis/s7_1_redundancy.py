"""S7-1 part 1: is the plan's direction fixed by the contact point and the instance's geometry? (AFFO-89; numpy, no
outcomes.)

Per training sample (`s7_1_samples.TrainSample`): the residual of the plan's closing line / approach against the
geometric default
of `s7_1_geometry`; and, per instance, the groups of samples whose contacts lie within `same_contact.radius_m` of
each other with
the number of different directions in them (closing lines, or approaches, that differ by `same_contact.differ_deg`).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from affordance_vla.analysis.s7_1_geometry import direction_angle_deg, geometric_default, line_angle_deg
from affordance_vla.analysis.s7_1_samples import TrainSample


def residual_rows(
    samples: Sequence[TrainSample], surfaces: Mapping[tuple[str, str], object], geometry: Mapping
) -> list[dict]:
    """One row per sample: kind, task, instance, residuals in degrees (approach is None when the plan has none)."""
    out = []
    for s in samples:
        surf = surfaces[(s.task, s.instance)]
        d = geometric_default(surf.points, surf.normals, s.contact, geometry["neighbour_radius_m"],
                              geometry["min_neighbours"], geometry["bar_elongation"])
        has_app = bool(np.linalg.norm(s.approach) > 0)
        out.append({
            "task": s.task, "kind": s.kind, "name": s.name, "instance": s.instance, "bar_like": d.bar_like,
            "closing_deg": line_angle_deg(s.closing, d.closing),
            "approach_deg": direction_angle_deg(s.approach, d.approach) if has_app else None,
            "approach_line_deg": line_angle_deg(s.approach, d.approach) if has_app else None,
            "closing_to_nearest_axis_deg": min(line_angle_deg(s.closing, a) for a in d.axes),
        })
    return out


def _share(values: Sequence[float], limit: float) -> float | None:
    return sum(v <= limit for v in values) / len(values) if values else None


def summarize(rows: Sequence[dict], key: str, limits: Sequence[float] = (15.0, 30.0)) -> dict:
    values = sorted(r[key] for r in rows if r[key] is not None)
    if not values:
        return {"n": 0}
    q = np.percentile(values, [50, 90])
    return {"n": len(values), "median": float(q[0]), "p90": float(q[1]),
            **{f"share_le_{int(x)}": _share(values, x) for x in limits}}


def residual_summary(rows: Sequence[dict]) -> dict:
    """By task and kind (`demo`, `a`, `b`, `all`): closing, approach (direction) residuals."""
    out: dict = {}
    for task in sorted({r["task"] for r in rows}):
        mine = [r for r in rows if r["task"] == task]
        for kind in ("demo", "a", "b", "all"):
            sel = mine if kind == "all" else [r for r in mine if r["kind"] == kind]
            out[f"{task}/{kind}"] = {"closing": summarize(sel, "closing_deg"),
                                     "approach": summarize(sel, "approach_deg"),
                                     "approach_line": summarize(sel, "approach_line_deg"),
                                     "bar_like_share": sum(r["bar_like"] for r in sel) / len(sel) if sel else None}
    return out


def _differs(a: TrainSample, b: TrainSample, deg: float) -> bool:
    if line_angle_deg(a.closing, b.closing) >= deg:
        return True
    both = np.linalg.norm(a.approach) > 0 and np.linalg.norm(b.approach) > 0
    return bool(both and direction_angle_deg(a.approach, b.approach) >= deg)


def _components(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in edges:
        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _distinct(members: Sequence[TrainSample], deg: float) -> int:
    """Greedy count of directions in a group: a sample opens a new one when it differs from every kept
    representative."""
    kept: list[TrainSample] = []
    for s in members:
        if not any(not _differs(s, k, deg) for k in kept):
            kept.append(s)
    return len(kept)


def same_contact(samples: Sequence[TrainSample], radius_m: float, differ_deg: float) -> dict:
    """Per task: samples with a neighbour (same instance, contacts within `radius_m`), samples with a differing
    neighbour,
    contact groups (connected components of the neighbour relation) by size and number of different directions."""
    out: dict = {}
    for task in sorted({s.task for s in samples}):
        mine = [s for s in samples if s.task == task]
        near, conflict = [False] * len(mine), [False] * len(mine)
        edges: list[tuple[int, int]] = []
        pair_kinds: Counter = Counter()
        for i, a in enumerate(mine):
            for j in range(i + 1, len(mine)):
                b = mine[j]
                if a.instance != b.instance or np.linalg.norm(a.contact - b.contact) > radius_m:
                    continue
                edges.append((i, j))
                near[i] = near[j] = True
                if _differs(a, b, differ_deg):
                    conflict[i] = conflict[j] = True
                    pair_kinds["+".join(sorted((a.kind, b.kind)))] += 1
        groups = [g for g in _components(len(mine), edges) if len(g) > 1]
        sizes = Counter(min(len(g), 5) for g in groups)
        ndir = Counter(min(_distinct([mine[i] for i in g], differ_deg), 4) for g in groups)
        n_near, n_conf = sum(near), sum(conflict)
        out[task] = {"samples": len(mine), "with_neighbour": n_near, "with_differing_neighbour": n_conf,
                     "share_of_all": n_conf / len(mine), "share_of_with_neighbour": n_conf / n_near if n_near else None,
                     "groups": len(groups), "group_sizes": dict(sorted(sizes.items())),
                     "directions_per_group": dict(sorted(ndir.items())), "differing_pair_kinds": dict(pair_kinds),
                     "by_kind": {k: [sum(c for c, s in zip(conflict, mine) if s.kind == k),
                                     sum(c for c, s in zip(near, mine) if s.kind == k),
                                     sum(s.kind == k for s in mine)] for k in ("demo", "a", "b")}}
    return out


def reading(task_summary: Mapping, conflict: Mapping, cfg: Mapping) -> dict:
    """The descriptive reading of part 1 for one task (the rules are in `configs/rc365/s7_1/analysis.yaml`)."""
    c = task_summary["closing"]
    share_close = c[f"share_le_{int(cfg['close_share_deg'])}"]
    geo = ("determined" if c["median"] <= cfg["close_median_deg"] and share_close >= cfg["close_share_min"]
           else "not determined" if c["median"] >= cfg["far_median_deg"] else "partly")
    share = conflict["share_of_with_neighbour"]
    same = (None if share is None else "adds information" if share >= cfg["conflict_share_info"]
            else "redundant" if share < cfg["conflict_share_redundant"] else "partly")
    return {"geometric_default": geo, "same_contact": same}
