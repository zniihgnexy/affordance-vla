"""AFFO-59 S3-1 closed loop (CPU, numpy): L1, L2, L3 scored as S2-2 (S1-2's Q1 rules, every episode in the
denominator), paired comparisons by scene, and the angle errors of the 3D content at the first event.

Per model: success given the true and given the moved plan, `followed` within 3 / 5 cm of the contact the policy was
given, `f` (the paired displacement along the shift, in units of 10 cm). Paired by scene (task, seed) for the pairs of
the config: difference of f, of success (true plan, moved plan) and of `followed` (moved plan), with 95 % intervals
(scenes resampled). Pose: for the episodes given the TRUE plan whose record has `first_event_pose`, the angle between
the gripper's approach direction at the first event and the plan's approach, and between its closing line and the
plan's closing line (degrees; the approach error is undefined when the gripper hardly moved). Writes
`closed_loop_summary.json` and `closed_loop_tables.md` under `out`.

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_closed_loop_report.py \
      --config configs/rc365/s3_1/closed_loop.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s1_2_q1_rescore import read_contacts, read_rows  # noqa: E402
from s2_2_closed_loop_report import table  # noqa: E402

from affordance_vla.analysis.plan_follow_rescore import (  # noqa: E402
    bootstrap_mean,
    bootstrap_share,
    difference_of_means,
    episode_metrics,
    summarise_model,
)
from affordance_vla.config import load_config, resolved  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
GOOD_DEG = 20.0  # an error within this angle counts as "pointing the planned way" in the share reported


def scene_values(rows: list[dict], contacts: dict, radii: list[float], shift_m: float, pairs: dict) -> dict:
    """{name: {scene: value}} of every number that is compared between models, scene = (task, index)."""
    out: dict[str, dict] = {"f": {k[:1] + k[2:]: v["f"] for k, v in pairs.items()}}
    for row in rows:
        key = (row["task"], row["condition"], row["index"])
        m = episode_metrics(row, np.array(contacts[key]["contact"]), np.array(contacts[key]["shift"]), radii)
        scene = (row["task"], row["index"])
        out.setdefault(f"success_{m['given']}", {})[scene] = float(m["success"])
        if m["given"] == "moved":
            for r in radii:
                name = f"outcome_{int(round(r * 100))}"
                out.setdefault(f"followed_{int(round(r * 100))}", {})[scene] = float(m[name] == "followed")
    return out


def pose_errors(path: Path) -> dict:
    """Angle errors at the first event of the episodes given the true plan (rows with a recorded pose)."""
    rows = [r for r in read_rows(path) if r.get("plan_given") == "true"]
    posed = [r["plan"]["first_event_pose"] for r in rows if r["plan"].get("first_event_pose")]
    out: dict = {"n_true_episodes": len(rows), "n_with_event": len(posed)}
    for name in ("approach_err_deg", "closing_err_deg"):
        values = [p[name] for p in posed if p[name] is not None]
        out[name] = {**bootstrap_mean(values, 4000, 0),
                     "share_within": bootstrap_share([v <= GOOD_DEG for v in values], 4000, 0)}
    out["keys"] = {f"{r['task']}/{r['index']}": r["plan"]["first_event_pose"] for r in rows
                   if r["plan"].get("first_event_pose")}
    return out


def fmt(block: dict, digits: int = 2) -> str:
    return f"{block['mean']:.{digits}f} [{block['low']:.{digits}f}, {block['high']:.{digits}f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)["closed_loop"]
    contacts = read_contacts(W / cfg["contacts"])
    summary, scenes, missing = {}, {}, []
    for name, (root, run) in cfg["models"].items():
        path = W / root / run / "episodes.jsonl"
        if not path.exists():
            missing.append(name)
            continue
        rows = [r for r in read_rows(path) if r["condition"] == "A"]
        summary[name] = summarise_model(rows, contacts, cfg["radii_m"], cfg["shift_m"], cfg["n_boot"], cfg["seed"])
        scenes[name] = scene_values(rows, contacts, cfg["radii_m"], cfg["shift_m"], summary[name].pop("pairs"))
    paired = {}
    for first, second in cfg["paired"]:
        if first in scenes and second in scenes:
            paired[f"{first} - {second}"] = {
                what: difference_of_means(scenes[first][what], scenes[second][what], cfg["n_boot"], cfg["seed"])
                for what in scenes[first] if what in scenes[second]}
    pose = {name: pose_errors(W / root / run / "episodes.jsonl") for name, (root, run) in cfg["pose"].items()
            if (W / root / run / "episodes.jsonl").exists()}
    radii = [int(round(r * 100)) for r in cfg["radii_m"]]
    text = ["# S3-1 closed loop: plan-content levels (condition A, 8 tasks x 10 seeds, every episode counted)\n\n",
            table(summary, radii),
            "\n## Paired by scene (first minus second; mean difference [95%, scenes resampled])\n\n"]
    columns = list(next(iter(paired.values()), {}))
    text += ["| pair | " + " | ".join(columns) + " |\n", "| --- | " + " | ".join("---" for _ in columns) + " |\n"]
    for name, row in paired.items():
        text.append(f"| {name} | " + " | ".join(f"{fmt(v)} (n={v['n']})" for v in row.values()) + " |\n")
    text += ["\n## Pose at the first event, episodes given the true plan (degrees)\n\n",
             "| model | episodes | with a first event | approach error mean [95%] / median | "
             f"within {GOOD_DEG:.0f} deg | closing error mean [95%] / median | within {GOOD_DEG:.0f} deg |\n",
             "| --- | --- | --- | --- | --- | --- | --- |\n"]
    for name, p in pose.items():
        a, c = p["approach_err_deg"], p["closing_err_deg"]
        within = [f"{x['share_within']['k']}/{x['share_within']['n']}" for x in (a, c)]
        text.append(f"| {name} | {p['n_true_episodes']} | {p['n_with_event']} "
                    f"| {fmt(a, 1)} / {a['median']:.1f} (n={a['n']}) | {within[0]} "
                    f"| {fmt(c, 1)} / {c['median']:.1f} (n={c['n']}) | {within[1]} |\n")
    if missing:
        text.append(f"\nNot run: {', '.join(missing)}\n")
    out = W / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "closed_loop_summary.json").write_text(json.dumps(
        {"models": summary, "paired": paired, "pose": pose, "not_run": missing,
         "config": resolved(load_config(REPO / args.config, args.set), args.config, args.set, REPO)["_source"]},
        indent=1, default=float))
    (out / "closed_loop_tables.md").write_text("".join(text))
    print("".join(text))


if __name__ == "__main__":
    main()
