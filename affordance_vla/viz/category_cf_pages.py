"""R1 review pages of the category-level paired counterfactuals (AFFO-63, S4-1): one page per drawn pair.

A page shows the original demonstration and its counterfactual (another grasp on the same handle) side by side: four
replay keyframes of each (approach, contact, post-contact 2 s, end), the two interaction records as one table (source
of every field; yellow = read from the simulator, not from the category map), the gripper path of both in the robot base
frame (orange the counterfactual, grey the original) and the gripper opening, and the verdict. Colours and units as in
`category_pages`: 3D in the robot base frame, cm and degrees.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.viz import draw
from affordance_vla.viz.category_pages import FILLED, GREY, GRIPPER, MODEL, TRUTH, angle_deg, header
from affordance_vla.viz.style import INK, save, setup

KEY_NAMES = ("approach", "contact", "post-contact", "end")


def read_frames(video: Path, steps: list[int]) -> list[np.ndarray]:
    """RGB frames of an mp4 at the given steps."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for step in steps:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.clip(step, 0, n - 1)))
        ok, frame = cap.read()
        out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else np.zeros((256, 256, 3), np.uint8))
    cap.release()
    return out


def keyframe_steps(close: int, n: int, fps: int = 20) -> list[int]:
    """approach (1.5 s before the closing command), contact, post-contact (2 s after), end."""
    return [int(np.clip(s, 0, n - 1)) for s in (close - int(1.5 * fps), close, close + 2 * fps, n - 1)]


def record_rows(rec_a: dict, rec_b: dict, ev_a: dict, ev_b: dict) -> list[tuple[list[str], str | None]]:
    """Rows (cells, background) of the two records: field, original, counterfactual, change, unit, frame, source."""
    ga, gb = rec_a["grasps"][0], rec_b["grasps"][0]
    pa, pb = np.asarray(ga["point"]), np.asarray(gb["point"])
    cm = lambda v: "(" + ", ".join(f"{100 * x:.1f}" for x in v) + ")"  # noqa: E731
    deg = lambda x: f"{x:.1f}"  # noqa: E731
    vec = lambda v: "(" + ", ".join(f"{x:+.2f}" for x in v) + ")"  # noqa: E731
    src = ga["kind"]
    rows: list[tuple[list[str], str | None]] = [
        (["contact point", cm(pa), cm(pb), f"{100 * np.linalg.norm(pb - pa):.1f} cm", "cm", "base", src], None),
        (
            [
                "closing line",
                vec(ga["closing"]),
                vec(gb["closing"]),
                deg(angle_deg(np.asarray(ga["closing"]), np.asarray(gb["closing"]))),
                "deg",
                "base",
                src,
            ],
            None,
        ),
        (
            [
                "approach",
                vec(ga["approach"]),
                vec(gb["approach"]),
                deg(angle_deg(np.asarray(ga["approach"]), np.asarray(gb["approach"]), False)),
                "deg",
                "base",
                src,
            ],
            None,
        ),
    ]
    ma, mb = np.asarray(rec_a["meta"]["motion_base"]), np.asarray(rec_b["meta"]["motion_base"])
    if np.linalg.norm(ma) > 0.5:
        rows.append(
            (
                [
                    "post-contact motion",
                    vec(ma),
                    vec(mb),
                    deg(angle_deg(ma, mb, False)),
                    "deg",
                    "base",
                    "joint of the instance (sim)",
                ],
                FILLED,
            )
        )
    ca, cb = np.asarray(ev_a["contact"]), np.asarray(ev_b["contact"])
    rows.append(
        (
            [
                "plan: gripper at event",
                cm(ca),
                cm(cb),
                f"{100 * np.linalg.norm(cb - ca):.1f} cm",
                "cm",
                "base",
                "executed path (sim)",
            ],
            FILLED,
        )
    )
    rows.append(
        (
            [
                "event step",
                str(int(ev_a["event_step"])),
                str(int(ev_b["event_step"])),
                "",
                "step",
                "-",
                "executed path (sim)",
            ],
            FILLED,
        )
    )
    return rows


def table(ax, rows: list[tuple[list[str], str | None]]) -> None:
    ax.axis("off")
    head = ["field", "original", "counterfactual", "change", "unit", "frame", "source"]
    t = ax.table(
        cellText=[r[0] for r in rows],
        colLabels=head,
        loc="upper left",
        cellLoc="left",
        colWidths=[0.16, 0.19, 0.19, 0.09, 0.05, 0.06, 0.22],
    )
    t.auto_set_font_size(False)
    t.set_fontsize(7.6)
    t.scale(1, 1.5)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#d8d8d8")
        if i == 0:
            cell.set_facecolor("#e9edf3")
        elif rows[i - 1][1]:
            cell.set_facecolor(rows[i - 1][1])
        elif j == 6:
            cell.set_text_props(color=MODEL)


def path_panel(ax, rel_a: np.ndarray, rel_b: np.ndarray, ev_a: int, ev_b: int, view: tuple[int, int]) -> None:
    ax.plot(*(100 * rel_a).T, color=GREY, lw=1.6, ls="--", label="original")
    ax.plot(*(100 * rel_b).T, color=GRIPPER, lw=2.0, label="counterfactual")
    ax.scatter(*(100 * rel_a[ev_a]), s=40, color=GREY, edgecolors="white")
    ax.scatter(*(100 * rel_b[ev_b]), s=60, color=MODEL, edgecolors="white", zorder=5, label="contact (event)")
    ax.view_init(*view)
    ax.set_xlabel("x fwd (cm)", fontsize=6)
    ax.set_ylabel("y left (cm)", fontsize=6)
    ax.tick_params(labelsize=6)


def cf_page(
    out: Path,
    head: list[str],
    frames_a: list[np.ndarray],
    frames_b: list[np.ndarray],
    rows: list,
    rel_a: np.ndarray,
    rel_b: np.ndarray,
    ev_a: int,
    ev_b: int,
    grip_a: np.ndarray,
    grip_b: np.ndarray,
    verdict: list[str],
    ok: bool,
) -> Path:
    setup()
    fig = plt.figure(figsize=(17, 14.5))
    gs = fig.add_gridspec(4, 6, top=0.90, bottom=0.04, left=0.03, right=0.985, hspace=0.32, wspace=0.12)
    for r, (frames, label, colour) in enumerate(
        ((frames_a, "original demonstration", GREY), (frames_b, "counterfactual", GRIPPER))
    ):
        for c, name in enumerate(KEY_NAMES):
            ax = fig.add_subplot(gs[r, c])
            draw.show_image(ax, frames[c])
            ax.set_title(f"{label}: {name}", fontsize=8, loc="left", color=colour)
    ax = fig.add_subplot(gs[0:2, 4:6], projection="3d")
    path_panel(ax, rel_a, rel_b, ev_a, ev_b, (22, -60))
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("gripper path, robot base frame (cm)", fontsize=8.5, loc="left")
    ax = fig.add_subplot(gs[2, 4:6])
    ax.plot(grip_a, color=GREY, lw=1.4, ls="--", label="original")
    ax.plot(grip_b, color=GRIPPER, lw=1.8, label="counterfactual")
    ax.set_ylim(-1.15, 1.15)
    ax.set_xlabel("step (20 Hz)", fontsize=7)
    ax.set_title("gripper command (-1 open, +1 close)", fontsize=8.5, loc="left")
    ax.legend(fontsize=7)
    table(fig.add_subplot(gs[2, 0:4]), rows)
    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")
    ax.text(0.0, 1.0, "\n".join(verdict), va="top", fontsize=9, family="monospace", color=TRUTH if ok else MODEL)
    header(fig, [f"Counterfactual page: {head[0]}", *head[1:]], bad=not ok)
    return save(fig, out)


def generation_table_figure(summary: dict, out: Path) -> Path:
    """The generation success of every platform x variant (kept / tried) as a table figure."""
    setup()
    rows = []

    def add(task: str, name: str, d: dict) -> None:
        rate = d["kept"] / d["tried"] if d["tried"] else float("nan")
        rows.append([task, name, str(d["tried"]), str(d["env_success"]), str(d["kept"]), f"{rate:.3f}"])

    for task, s in summary.items():
        for name, d in s["by_variant"].items():
            add(task, name, d)
        add(task, "ALL (b) another grasp, same instance", s)
        for name, d in s.get("swap", {}).get("by_variant", {}).items():
            add(task, name.replace("=+0", "") + " (a) another instance", d)
        if "swap" in s:
            add(task, "ALL (a) another instance, same category", s["swap"])
            add(task, "ALL (a)+(b)", s["all"])
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(rows) + 1.2))
    ax.axis("off")
    t = ax.table(
        cellText=rows,
        colLabels=["platform", "variant", "tried", "env success", "kept (replay ok)", "rate"],
        loc="center",
        cellLoc="left",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1, 1.4)
    for (i, _), cell in t.get_celld().items():
        cell.set_edgecolor("#d8d8d8")
        if i == 0:
            cell.set_facecolor("#e9edf3")
        elif rows[i - 1][1].startswith("ALL"):
            cell.set_text_props(fontweight="bold")
    ax.set_title(
        "Generation success per platform and variant (kept = environment success and exact replay)",
        fontsize=9,
        loc="left",
        color=INK,
    )
    return save(fig, out)


def load_record(path: Path) -> dict:
    return json.loads(Path(path).read_text())
