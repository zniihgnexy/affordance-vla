"""S6-2 figure: ONE episode told through, K-GT / K-GT-Dwrong / K-GT-Dnone on the same seed (AFFO-83; CPU, matplotlib).

Per column (one group): top, the gripper's path seen from above in the robot base frame (x forward, y left; the 3D lines are drawn by their
horizontal part), the contact the plan points at, the closing line the policy WAS GIVEN (red: edited; blue: K-GT's, unedited), the TRUE label's
closing line (green) and the closing line the gripper really had at its first event (black); below it the finger opening against the step
with the first event marked; a caption line with the numbers. All numbers are read from the episode records and `replay/*/episode.json`.
Episode choice (written before the results): the first index of M_seen, in index order, where all three groups have a first event and the three
outcomes are not all the same; if there is none, index 0. `--index` overrides.
  python scripts/rc365/s6_2_plot_example.py --out $W/runs/rc365_category/s6_2_v1/figures/example.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis import s6_2_stats as s6  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
TASK = {"M": "CoffeeSetupMug", "D": "OpenDrawer"}
GROUPS = (s6.REF, *s6.GROUPS)
NAMES = {"K-GT": "K-GT (plan as labelled)", "K-GT-Dwrong": "K-GT-Dwrong (approach, closing turned 90°)", "K-GT-Dnone": "K-GT-Dnone (approach, closing removed)"}
BLUE, RED, GREEN, INK = "#2f5de0", "#d6432f", "#2e9e4f", "#222222"
LINE_CM = 6.0  # drawn length of a closing line (half-length each side), centimetres


def read_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def load(old: Path, new: Path, cell: str) -> dict[str, dict[int, dict]]:
    out = {s6.REF: {r["index"]: r for r in read_rows(old / s6.REF / "episodes.jsonl") if r["condition"] == cell}}
    for g in s6.GROUPS:
        out[g] = {r["index"]: r for r in read_rows(new / g / "episodes.jsonl") if r["condition"] == cell}
    return out


def has_event(row: dict) -> bool:
    return bool(((row.get("plan") or {}).get("first_event_pose")))


def choose(rows: dict[str, dict[int, dict]]) -> int:
    common = sorted(set.intersection(*(set(v) for v in rows.values())))
    for i in common:
        if all(has_event(rows[g][i]) for g in GROUPS) and len({bool(rows[g][i]["success"]) for g in GROUPS}) > 1:
            return i
    return 0


def queries(folder: Path, cell: str, task: str, index: int) -> list[dict]:
    return json.loads((folder / "replay" / cell / f"{task}_{index:03d}" / "episode.json").read_text())["plan_queries"]


def line_xy(centre: np.ndarray, direction: np.ndarray, colour: str, ax, label: str, style: str = "-") -> None:
    d = np.asarray(direction, dtype=float)[:2]
    if np.linalg.norm(d) < 1e-6:  # a vertical line has no horizontal part to draw
        ax.plot(*centre[:2] * 100, marker="x", color=colour, ms=9, ls="none", label=label + " (vertical)")
        return
    d = d / np.linalg.norm(d) * LINE_CM
    ax.plot([centre[0] * 100 - d[0], centre[0] * 100 + d[0]], [centre[1] * 100 - d[1], centre[1] * 100 + d[1]], style, color=colour, lw=3, label=label)


def column(ax_path, ax_open, group: str, row: dict, qs: list[dict]) -> str:
    trace = np.array(row["trace"])
    pose = (row["plan"].get("first_event_pose")) or {}
    step_event = (row["plan"].get("first_event_step"))
    ax_path.plot(trace[:, 1] * 100, trace[:, 2] * 100, "-o", color="#555555", ms=3, lw=1.5, label="gripper path")
    ax_path.plot(*trace[0, 1:3] * 100, "s", color=INK, ms=8, label="start")
    use = [q for q in qs if step_event is None or q["step"] <= step_event] or qs[:1]
    q = use[-1]
    contact = np.array(q["contact"])
    ax_path.plot(*contact[:2] * 100, "*", color=GREEN, ms=18, label="contact in the plan")
    given, made = np.array(q["plan"]), np.array(q.get("plan_unedited", q["plan"]))
    line_xy(contact, made[9:12], GREEN, ax_path, "true closing line (label)", "-")
    if group != s6.REF:
        line_xy(contact, given[9:12], RED, ax_path, "closing line given to the policy", "--")
    else:
        line_xy(contact, given[9:12], BLUE, ax_path, "closing line given to the policy", "--")
    if pose.get("closing_line"):
        line_xy(trace[min(len(trace) - 1, int(np.argmin(np.abs(trace[:, 0] - (step_event or 0)))))][1:4], pose["closing_line"], INK, ax_path, "gripper's closing line at the first event", ":")
    ax_path.set_aspect("equal", adjustable="datalim")
    ax_path.set_xlabel("x forward (cm, base frame)")
    ax_path.set_ylabel("y left (cm)")
    ax_path.set_title(NAMES[group], fontsize=12, loc="left")
    ax_path.grid(alpha=0.25)
    ax_open.plot(trace[:, 0], trace[:, 4], color="#555555")
    if step_event is not None:
        ax_open.axvline(step_event, color=RED, ls="--", lw=1.5)
        ax_open.text(step_event, ax_open.get_ylim()[1], " first event", color=RED, va="top", fontsize=9)
    ax_open.set_xlabel("environment step")
    ax_open.set_ylabel("finger opening (gripper_qpos[0])")
    ax_open.grid(alpha=0.25)
    near = row["plan"].get("first_event_to_point_m")
    fmt = lambda v: "-" if v is None else f"{v:.0f}°"  # noqa: E731
    return (f"{'success' if row['success'] else 'failed'}, {row['steps']} steps\nfirst event: step {step_event}, "
            f"{'-' if near is None else f'{100 * near:.1f} cm'} from the true contact\n"
            f"closing-line error {fmt(pose.get('closing_err_deg'))}, approach error {fmt(pose.get('approach_err_deg'))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", type=Path, default=W / "runs/rc365_category/s5_1_v1/eval")
    ap.add_argument("--new", type=Path, default=W / "runs/rc365_category/s6_2_v1/eval")
    ap.add_argument("--cell", default=s6.HEADLINE_CELL)
    ap.add_argument("--index", type=int)
    ap.add_argument("--groups", nargs="+", default=list(GROUPS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = load(args.old, args.new, args.cell)
    rows = {g: v for g, v in rows.items() if g in args.groups and v}
    index = args.index if args.index is not None else choose(rows)
    task = TASK[args.cell[0]]
    fig, axes = plt.subplots(2, len(rows), figsize=(7.0 * len(rows), 10.5), gridspec_kw={"height_ratios": [3, 1.3]}, squeeze=False)
    captions = []
    for k, (group, by_index) in enumerate(rows.items()):
        folder = (args.old if group == s6.REF else args.new) / group
        captions.append(column(axes[0][k], axes[1][k], group, by_index[index], queries(folder, args.cell, task, index)))
    for k, text in enumerate(captions):
        axes[1][k].set_title(text, fontsize=10, loc="left", family="monospace")
    h, lab = axes[0][1 if len(rows) > 1 else 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.suptitle(f"S6-2, one episode: {args.cell} index {index} (same seed, kitchen and object in every column)", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(args.out, "index", index)


if __name__ == "__main__":
    main()
