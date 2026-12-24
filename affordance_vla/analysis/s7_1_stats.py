"""S7-1 part 2: does the first-event direction error go with success? (AFFO-89; standard library only.)

PRE-REGISTERED (committed before any `success` field of the eval runs was read for S7-1). After that, additions
only; a changed
rule is a new, named version next to this one. Rows are the episode records of the S5-1 / S5-4 / S6-2 `episodes.jsonl`
(`group`, `condition` = cell, `index`, `success`, `plan`).

Rules
-----
* Episodes: the mug cells `M_seen`, `M_tall_thin` of the seven groups C0, I-GT, K-GT, K-Pred, K-Pred-Reg, K-GT-Dwrong,
  K-GT-Dnone (840 episodes). Error = `plan.first_event_pose.closing_err_deg` (the closing line) or `.approach_err_deg`
  (the approach), degrees, the gripper at the first event against the TRUE label (also for the groups given a
  changed plan). An
  episode without that number has no first event for that metric and is left out of it.
* Strata: (group, cell). Inside a stratum with `n >= min_stratum` episodes, sort by (error, index) ascending, `k = n
  // 3`; the first
  `k` are LOW, the last `k` HIGH, the rest MIDDLE. Smaller strata are dropped and counted. Tertiles are within
  strata so that
  differences in success between groups and cells do not make the contrast.
* Contrast = success rate of all LOW episodes minus that of all HIGH episodes of the scope, in points (x100).
* Interval: cluster bootstrap. A cluster = (cell, index): the groups share a cell's scene and seed at one index, so
  all episodes of a
  cluster move together. `count` resamples of the clusters with replacement, `random.Random(seed)`, tertile
  membership held fixed;
  95 % interval = 2.5 and 97.5 percentiles (nearest rank).
* Verdict on the pooled contrast (both cells, all seven groups): `useful` if contrast >= `useful_points` and the
  interval excludes 0;
  `not visible` if contrast < `none_points` and the interval contains 0; `weak` otherwise. Closing line and approach
  get one
  verdict each; the closing line is the primary.
* Position controls (reported with the same verdict rule applied, not part of the verdict): A = only episodes whose
  `plan.first_event_to_point_m` <= `followed_m` (tertiles within (group, cell) of that subset); B = strata (group,
  cell, position
  bin) with bins at `bins_m` (episodes without a position error are left out).
* Scopes reported: pooled; each cell; each group; each (group, cell); the groups given the true plan (I-GT, K-GT).
* Failure classes: S5-1's tree (`s5_1_stats.classify`): record_wrong, not_followed, followed_failed (the first event
  is within 5 cm
  of the true point and the episode failed: the hand was there and the grasp or the carry failed, called "slip" in
  the issue),
  success. Medians of both errors per class.
"""
from __future__ import annotations

import bisect
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from affordance_vla.analysis.s5_1_stats import classify

METRICS = {"closing": "closing_err_deg", "approach": "approach_err_deg"}


def load_rows(base: Path, runs: Iterable[Mapping]) -> list[dict]:
    rows: list[dict] = []
    for run in runs:
        for group in run["groups"]:
            path = Path(base) / run["dir"] / group / "episodes.jsonl"
            rows += [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return rows


def episodes(rows: Iterable[dict], cells: Sequence[str]) -> list[dict]:
    """One record per episode of the given cells with what the analysis needs."""
    out = []
    for r in rows:
        if r["condition"] not in cells:
            continue
        plan = r.get("plan") or {}
        pose = plan.get("first_event_pose") or {}
        out.append({"group": r["group"], "cell": r["condition"], "index": r["index"],
                    "success": int(bool(r["success"])),
                    "closing": pose.get("closing_err_deg"), "approach": pose.get("approach_err_deg"),
                    "pos": plan.get("first_event_to_point_m"), "cls": classify(r)[0]})
    return out


def percentile(sorted_values: Sequence[float], q: float) -> float:
    import math
    k = min(len(sorted_values) - 1, max(0, math.ceil(q / 100 * len(sorted_values)) - 1))
    return sorted_values[k]


def label_tertiles(
    items: Sequence[dict], metric: str, stratum: Callable[[dict], Any], min_stratum: int
) -> tuple[list[dict], dict]:
    """Items with a `tertile` field ('low' / 'mid' / 'high'); items of too small strata are left out. Returns
    (items, info)."""
    by: dict[Any, list[dict]] = defaultdict(list)
    for it in items:
        if it[metric] is not None:
            by[stratum(it)].append(it)
    out, dropped = [], 0
    for key in sorted(by, key=str):
        group = sorted(by[key], key=lambda e: (e[metric], e["cell"], e["index"], e["group"]))
        if len(group) < min_stratum:
            dropped += len(group)
            continue
        k = len(group) // 3
        for i, e in enumerate(group):
            out.append({**e, "tertile": "low" if i < k else "high" if i >= len(group) - k else "mid"})
    return out, {"strata": len(by), "episodes": len(out), "dropped_small_strata": dropped,
                 "no_value": sum(it[metric] is None for it in items)}


def _cluster_counts(items: Sequence[dict]) -> dict[tuple, list[int]]:
    c: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # low n, low wins, high n, high wins
    for e in items:
        if e["tertile"] == "low":
            c[(e["cell"], e["index"])][0] += 1
            c[(e["cell"], e["index"])][1] += e["success"]
        elif e["tertile"] == "high":
            c[(e["cell"], e["index"])][2] += 1
            c[(e["cell"], e["index"])][3] += e["success"]
    return c


def contrast(items: Sequence[dict], count: int, seed: int) -> dict[str, Any]:
    """Low-tertile minus high-tertile success, in points, with a cluster-bootstrap interval."""
    counts = _cluster_counts(items)
    keys = sorted(counts)
    tot = [sum(counts[k][i] for k in keys) for i in range(4)]
    if not keys or tot[0] == 0 or tot[2] == 0:
        return {"n_low": tot[0], "n_high": tot[2], "difference": None}
    rng = random.Random(seed)
    boots = []
    for _ in range(count):
        s = [0, 0, 0, 0]
        for _k in keys:
            c = counts[keys[rng.randrange(len(keys))]]
            for i in range(4):
                s[i] += c[i]
        if s[0] and s[2]:
            boots.append(100 * (s[1] / s[0] - s[3] / s[2]))
    boots.sort()
    return {"n_low": tot[0], "wins_low": tot[1], "n_high": tot[2], "wins_high": tot[3],
            "rate_low": tot[1] / tot[0], "rate_high": tot[3] / tot[2],
            "difference": 100 * (tot[1] / tot[0] - tot[3] / tot[2]),
            "ci95": [percentile(boots, 2.5), percentile(boots, 97.5)] if boots else None, "clusters": len(keys)}


def verdict(result: Mapping, useful: float, none: float) -> str | None:
    d, ci = result.get("difference"), result.get("ci95")
    if d is None or ci is None:
        return None
    if d >= useful and ci[0] > 0:
        return "useful"
    if d < none and ci[0] <= 0 <= ci[1]:
        return "not visible"
    return "weak"


def position_bin(pos: float | None, bins: Sequence[float]) -> int | None:
    return None if pos is None else bisect.bisect_left(list(bins), pos)


def analysis(items: Sequence[dict], metric: str, cfg: Mapping, control: str = "none") -> dict[str, Any]:
    """One contrast for a scope: `control` is none | A | B (see the module doc)."""
    boot, pos = cfg["bootstrap"], cfg["position"]
    if control == "A":
        items = [e for e in items if e["pos"] is not None and e["pos"] <= pos["followed_m"]]
    def stratum(e: dict) -> tuple:
        if control == "B":
            return (e["group"], e["cell"], position_bin(e["pos"], pos["bins_m"]))
        return (e["group"], e["cell"])

    if control == "B":
        items = [e for e in items if e["pos"] is not None]
    labelled, info = label_tertiles(items, metric, stratum, cfg["min_stratum"])
    res = contrast(labelled, boot["count"], boot["seed"])
    res["verdict"] = verdict(res, cfg["verdict"]["useful_points"], cfg["verdict"]["none_points"])
    res["info"] = info
    low = [e[metric] for e in labelled if e["tertile"] == "low"]
    high = [e[metric] for e in labelled if e["tertile"] == "high"]
    res["error_deg"] = {"low_max": max(low) if low else None, "high_min": min(high) if high else None}
    return res


def scopes(items: Sequence[dict], cells: Sequence[str]) -> dict[str, list[dict]]:
    groups = sorted({e["group"] for e in items})
    out = {"pooled": list(items)}
    out |= {f"cell:{c}": [e for e in items if e["cell"] == c] for c in cells}
    out |= {f"group:{g}": [e for e in items if e["group"] == g] for g in groups}
    for g in groups:
        for c in cells:
            out[f"group:{g}/cell:{c}"] = [e for e in items if e["group"] == g and e["cell"] == c]
    out["true_plan_groups"] = [e for e in items if e["group"] in ("I-GT", "K-GT")]
    return out


def class_table(items: Sequence[dict]) -> dict[str, Any]:
    """Per failure class: episodes, successes, median closing / approach error."""
    def med(v: list[float]) -> float | None:
        v = sorted(v)
        if not v:
            return None
        m = len(v) // 2
        return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2
    out = {}
    for name, n in sorted(Counter(e["cls"] for e in items).items()):
        mine = [e for e in items if e["cls"] == name]
        out[name] = {"n": n, "wins": sum(e["success"] for e in mine),
                     "closing_median": med([e["closing"] for e in mine if e["closing"] is not None]),
                     "approach_median": med([e["approach"] for e in mine if e["approach"] is not None]),
                     "closing_n": sum(e["closing"] is not None for e in mine)}
    return out


def run_all(rows: Sequence[dict], cfg: Mapping) -> dict[str, Any]:
    items = episodes(rows, cfg["mug_cells"])
    result: dict[str, Any] = {"episodes": len(items), "with_closing": sum(e["closing"] is not None for e in items),
                              "with_approach": sum(e["approach"] is not None for e in items), "main": {}, "scopes": {},
                              "controls": {}, "classes": {}}
    for metric in METRICS:
        result["main"][metric] = analysis(items, metric, cfg)
        for control in ("A", "B"):
            result["controls"][f"{metric}/{control}"] = analysis(items, metric, cfg, control)
            for c in cfg["mug_cells"]:
                result["controls"][f"{metric}/{control}/cell:{c}"] = analysis(
                    [e for e in items if e["cell"] == c], metric, cfg, control)
    for name, sub in scopes(items, cfg["mug_cells"]).items():
        result["scopes"][name] = {m: analysis(sub, m, cfg) for m in METRICS}
        result["classes"][name] = class_table(sub)
    return result
