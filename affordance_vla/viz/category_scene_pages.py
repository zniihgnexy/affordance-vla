"""Instance pages of S4-0's scenes (AFFO-63, S4-1, round 2): the category label of an instance with no demonstration.

Reads `<run>/s40_scenes/<cell>/scene_<i>/` (written by `scripts/affordance/s4_1_s40_scenes.py`) and the category model;
no simulator. Same colours and layout as `category_pages.instance_page`, with no truth row: where a demonstration
would give the truth the page says so ("无数据：没有示范"). Under the layers: the geometry numbers read from the
instance alone (`category_geom`): the label's contact point to the instance's surface (cm), whether it lies on the
handle, the angle between the closing line and the handle's long axis, and for a drawer the angle between the
label's motion and the scene's slide joint.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.viz import category_pages as pages
from affordance_vla.viz import draw
from affordance_vla.viz.style import INK, MUTE, save, setup

NO_DEMO = "无数据：没有示范"
CJK_FONT = ["Droid Sans Fallback", "DejaVu Sans"]
MAX_STRIP = 4


def load_scene(root: Path) -> dict:
    """One scene folder: the label event, the frame (views, rgb) and the numbers."""
    root = Path(root)
    return {
        "event": pages.load_event(root),
        "frame": pages.load_frame(root, "far"),
        "numbers": json.loads((root / "numbers.json").read_text()),
    }


def _carried(ax, ev: dict, view: tuple, title: str) -> None:
    s = ev["surface_base"].astype(float)
    sc = ev["surface_score"].astype(float)
    p = np.asarray(ev["body_point_base"], float)
    near = np.linalg.norm(s - p, axis=1) < 0.16
    ax.scatter(*s[near].T, s=3.5, c=sc[near], cmap="Reds", vmin=0, vmax=max(sc.max(), 1e-6), linewidths=0)
    pages.arrows3d(ax, p, ev["closing"], ev["approach"], ev["motion"], pages.MODEL, label="category label")
    pages._limits(ax, p, 0.12)
    ax.view_init(*view)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xlabel("x fwd (m)", fontsize=6)
    ax.set_ylabel("y left (m)", fontsize=6)


def _mug(n: dict) -> str:
    """The mug instance of a scene (", mug_18"), empty for a drawer scene."""
    key = n.get("scene", {}).get("objects", {}).get("obj")
    return f", {key.split('/')[-1]}" if key else ""


def _banner(ax, text: str) -> None:
    ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="#ececec", ec=MUTE, lw=0.8))
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=10, color=MUTE, family=CJK_FONT)


def _axis_text(n: dict) -> str:
    """The angle of the closing line to the handle's long axis, or why there is none (a knob)."""
    if n["closing_vs_handle_axis_deg"] is None:
        return f"undefined (no long axis, singular value ratio {n['handle_axis_ratio']:.2f})"
    return f"{n['closing_vs_handle_axis_deg']:.0f} deg"


def numbers_lines(scenes: list[dict]) -> list[str]:
    """One line per scene, the demonstration-free geometry numbers."""
    lines = []
    for k, sc in enumerate(scenes):
        n = sc["numbers"]
        text = (
            f"scene {k} seed {n['seed']}{_mug(n)}: contact->surface {n['contact_to_surface_cm']:.2f} cm | "
            f"on the handle: "
            f"{'yes' if n['on_part'] else 'NO'} | closing line vs handle long axis "
            f"{_axis_text(n)}"
        )
        if "motion_vs_joint_deg" in n:
            text += f" | motion vs slide joint {n['motion_vs_joint_deg']:.1f} deg, open sign {'ok' if n['open_sign_ok'] else 'WRONG'}"  # noqa: E501
        lines.append(text)
    return lines


def scene_page(out: Path, name: str, head: list[str], model_field, scenes: list[dict], extra: dict) -> Path:
    """`scenes`: `load_scene` dicts (the first is drawn in full, up to `MAX_STRIP` in the strip); `extra`: the table."""
    setup()
    first = scenes[0]
    ev, fr = first["event"], first["frame"]
    fig = plt.figure(figsize=(17, 17))
    gs = fig.add_gridspec(
        7,
        5,
        height_ratios=[2.6, 1, 0.32, 1, 0.32, 1.1, 0.9],
        top=0.92,
        bottom=0.02,
        left=0.04,
        right=0.98,
        hspace=0.32,
        wspace=0.12,
    )
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    pages.field_panel(ax, model_field, name)
    for k, (vname, view) in enumerate(pages.VIEWS.items()):
        a = fig.add_subplot(gs[0, 1 + 2 * k : 3 + 2 * k], projection="3d")
        _carried(a, ev, view, f"carried to this instance - {vname}")
        if k == 0:
            a.legend(fontsize=7, loc="upper left")
    for c in range(2):
        pages.layer_row([fig.add_subplot(gs[1 + 2 * c, j]) for j in range(5)], fr["views"][c], fr["rgb"][c], False)
        _banner(fig.add_subplot(gs[2 + 2 * c, :]), f"truth row, camera {c}: {NO_DEMO}")
    for j, sc in enumerate(scenes[:MAX_STRIP]):
        a = fig.add_subplot(gs[5, j])
        vm = sc["frame"]["views"][0]
        draw.show_image(a, sc["frame"]["rgb"][0])
        e = sc["event"]
        draw.draw_candidate(a, vm.camera, e["body_point_base"], e["closing"], e["approach"], pages.MODEL)
        a.set_title(f"scene {j}: seed {sc['numbers']['seed']}{_mug(sc['numbers'])}", fontsize=7.5, loc="left")
    lines = numbers_lines(scenes) + [f"{k}: {v}" for k, v in extra.items()]
    fig.text(0.04, 0.13, "\n".join(lines), va="top", fontsize=8.6, family="monospace", color=INK)
    pages.header(fig, [f"Instance page (no demonstration): {name}", *head])
    return save(fig, out)


# (cell label, what the page says the condition is); pages of every S4-0 new shape and one seen instance per platform
PAGES = [
    ("M_tall_thin", "M tall_thin (a seen mug, x0.8 x0.8 x1.3)"),
    ("M_short_wide", "M short_wide (a seen mug, x1.25 x1.25 x0.75)"),
    ("M_long_handle", "M long_handle (target mug mug_8)"),
    ("M_seen", "M seen (pretrain mugs, one seen instance per platform)"),
    ("D_handle_small", "D handle_small (handle scale 0.7 1.0 0.7)"),
    ("D_handle_large", "D handle_large (handle scale 1.4 1.0 1.4)"),
    ("D_seen", "D seen (the kitchen style's own handle)"),
    *[(f"D_CabinetHandle{n}", f"D held-out handle CabinetHandle{n} (no demonstration shows it)")
      for n in ("020", "022", "036", "037", "040", "041")],
]  # fmt: skip
KIND_OF_CELL = {"M": "mug_handle", "D": "drawer_handle"}


def cell_scenes(out: Path, cell: str) -> list[dict]:
    root = Path(out) / "s40_scenes" / cell
    return [load_scene(p) for p in sorted(root.glob("scene_*")) if (p / "numbers.json").exists()]


def summary_row(cell: str, scenes: list[dict]) -> dict:
    """The demo-independent numbers of one cell over its scenes (a table row)."""
    n = [s["numbers"] for s in scenes]
    axis = [x["closing_vs_handle_axis_deg"] for x in n if x["closing_vs_handle_axis_deg"] is not None]
    row = {
        "cell": cell,
        "scenes": len(n),
        "instances": sorted({x["instance"] if cell.startswith("M") else "handle" for x in n}),
        "contact_to_surface_cm_max": max(x["contact_to_surface_cm"] for x in n),
        "centre_to_surface_cm_max": max(x["centre_to_surface_cm"] for x in n),
        "on_part": f"{sum(x['on_part'] for x in n)}/{len(n)}",
        "closing_vs_handle_axis_deg_median": float(np.median(axis)) if axis else None,
        "closing_vs_handle_axis_deg_range": [float(min(axis)), float(max(axis))] if axis else None,
        "closing_vs_handle_axis_undefined": len(n) - len(axis),
        "handle_axis_ratio_min": min(x["handle_axis_ratio"] for x in n if x.get("handle_axis_ratio") is not None),
    }
    if "motion_vs_joint_deg" in n[0]:
        m = [x["motion_vs_joint_deg"] for x in n]
        row |= {
            "motion_vs_joint_deg_max": float(max(m)),
            "open_sign_ok": f"{sum(x['open_sign_ok'] for x in n)}/{len(n)}",
        }
    return row


def scene_pages(cfg: dict, out: Path, media: Path, commit: str) -> list[dict]:
    """Draw `PAGES` (JPEG, `media`) and return the table rows of every cell that has scenes."""
    from affordance_vla.affordance import category as cat

    rows = []
    for cell, title in PAGES:
        scenes = cell_scenes(out, cell)
        if not scenes:
            continue
        model = cat.load_model(Path(out) / "model" / f"{KIND_OF_CELL[cell[0]]}.npz")
        row = summary_row(cell, scenes)
        head = [
            f"condition: {title} | scenes: first {len(scenes)} by seed order | group category:{model.kind} | commit {commit}",  # noqa: E501
            "Figure annotations in English; 3D in the robot base frame, cm and degrees. Red = category label. The label comes from the scene alone.",  # noqa: E501
        ]
        extra = {"cell summary": json.dumps({k: v for k, v in row.items() if k not in ("cell", "instances")})}
        page = scene_page(Path(media) / f"scene_{cell}.jpg", cell, head, model.field, scenes, extra)
        row["page"] = page.name
        rows.append(row)
    return rows
