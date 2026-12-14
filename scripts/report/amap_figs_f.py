"""Figure 10 of the affordance-map report (AFFO-81, section 11): one successful rim grasp of each shape in the simulator, the gripper at the
moment it closes, five mugs in one scene; and the key-frame strip of one attempt (simulator cameras). Data: `inputs/rim_sim/` (pulled by
`amap_pull_b.py`), attempts chosen by `amap_rim.pick_figure_attempts`.
"""

from __future__ import annotations

import amap_data as D
import amap_figs as F
import amap_figs_d as FD
import amap_figs_e as E
import amap_rim as R
import numpy as np
import plotly.graph_objects as go

STEP_LABELS = ("30 steps before the closing command", "the closing command", "15 steps later", "45 steps later (carrying)", "just before the release")


def load_moment(attempt_id: str) -> dict:
    z = np.load(R.RIM_SIM / "moments" / f"{attempt_id}.npz")
    return {k: z[k] for k in z.files}


ROW_X = 0.2  # Figure 10: one row of five mugs


def draw_grasp(fig: go.Figure, att: dict, shift: np.ndarray, first: bool, dots: float = 2.2) -> np.ndarray:
    """The mug and the gripper of one simulator attempt at the closing command, in the world frame, turned so that the grasp is on the left
    (-x) and the handle side on +x, moved by `shift`. Returns the grasp centre in the drawing."""
    m = load_moment(att["id"])
    pose = m["mug_pose"]
    surf = m["surface_body"].astype(float) @ pose[:3, :3].T + pose[:3, 3]
    centre, rot, opening = E.rim_grasp_frame(m)
    floor = np.array([surf[:, 0].mean(), surf[:, 1].mean(), surf[:, 2].min()])
    radial = centre[:2] - floor[:2]
    a = np.pi - np.arctan2(radial[1], radial[0])
    c, s = np.cos(a), np.sin(a)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    move = lambda p: (np.atleast_2d(p) - floor) @ turn.T + shift  # noqa: E731
    grey = F.points(move(surf), "mug surface", F.GREY, dots)
    grey.marker.opacity, grey.showlegend, grey.legendgroup = 0.5, first, "surface"
    fig.add_trace(grey)
    cw, rw = move(centre)[0], turn @ rot
    for mesh in FD.gripper(cw, rw, opening, showlegend=first):
        fig.add_trace(mesh)
    half = 0.5 * (opening + 2 * FD.FINGER_HALF_M[0])
    tp = F.points(np.array([cw - half * rw[:, 0], cw + half * rw[:, 0]]), "fingertips", "#d7301f", 7, "circle", {"color": "black", "width": 1})
    tp.showlegend, tp.legendgroup = first, "tips"
    fig.add_trace(tp)
    for tr in F.approach_arrow(cw, rw[:, 2], 0.045, first):
        fig.add_trace(tr)
    return cw


def fig_sim_grasps() -> go.Figure:
    """Figure 10: for each shape one successful attempt (the pick rule of `amap_rim.pick_figure_attempts`), the gripper at the closing
    command, in the world frame of the simulator, each mug moved to its own slot in one row."""
    picks = R.pick_figure_attempts(R.attempts())
    fig = go.Figure()
    for k, shape in enumerate(R.SHAPE_ORDER):
        if shape not in picks:
            continue
        att, shift = picks[shape], np.array([(k - 2) * ROW_X, 0.0, 0.0])
        draw_grasp(fig, att, shift, k == 0)
        lab = F.points([[shift[0], 0.0, -0.115]], "", "rgba(0,0,0,0)", 1, mode="text",
                       text=[f"<b>{shape}</b> (seed {att['seed']})<br>lifted {100 * att['lift_peak_m']:.0f} cm<br>{100 * att['rim_to_hand_at_release_m']:.1f} cm off"])  # fmt: skip
        lab.showlegend = False
        fig.add_trace(lab)
    ok = R.per_shape(R.attempts())
    tally = "  ".join(f"{s} {ok[s]['success']}/{ok[s]['attempts']}" for s in R.SHAPE_ORDER)
    F.layout(fig, "Figure 10. A rim grasp in the simulator, one success per shape",
             f"the gripper 15 steps after the closing command (the mug is held), fingertips on the wall (inside and outside the cup), handle to the right<br>"
             f"one attempt per shape chosen by a rule (section 11), not by looks<br>successes / attempts over all {len(R.attempts())} registered attempts: {tally}",
             "m", None, 500, axes=False)  # fmt: skip
    return F.zoom(fig, {"x": 0.0, "y": -1.05, "z": 0.22}, [-0.54, 0.5], [-0.12, 0.12], [-0.16, 0.25], 470)


def fig_rim_closeup() -> go.Figure:
    """Figure 10b: the first successful attempt of the rule (`seen` mug), close up: one finger inside the cup, one outside the wall, at the rim."""
    picks = R.pick_figure_attempts(R.attempts())
    shape = next(s for s in R.SHAPE_ORDER if s in picks)
    att = picks[shape]
    fig = go.Figure()
    cw = draw_grasp(fig, att, np.zeros(3), True, dots=3.0)
    surf = np.array([fig.data[0].x, fig.data[0].y, fig.data[0].z]).T
    near = surf[np.linalg.norm(surf - cw, axis=1) <= 0.02]  # the wall within 2 cm of the grasp centre
    fig.add_trace(F.points(near, "wall of the mug around the grasp (within 2 cm)", "#3b1a78", 6))
    held = 100 * float(att["rim_to_hand_at_release_m"])
    F.layout(fig, f"Figure 10b. Close-up: one finger inside the cup, one outside the wall ({shape}, {att['id'].split('_')[0]}, seed {att['seed']})",
             "the same moment as Figure 10, seen along the wall; the red dots are the fingertips, the blue arrow is the approach direction (down onto the rim)<br>"
             f"fingertip centre {100 * cw[2]:.1f} cm above the table, the mug is held; the grasp stayed within {held:.1f} cm of the grasped rim point at the release",
             "m", None, 600, axes=False)  # fmt: skip
    return F.zoom(fig, {"x": 0.0, "y": -0.95, "z": 0.2}, [cw[0] - 0.07, cw[0] + 0.09], [-0.06, 0.06], [cw[2] - 0.09, cw[2] + 0.1], 600)


def sequence_png(attempt_id: str, dest) -> None:
    """The 2 x 5 key-frame strip of one attempt: wrist camera and a side camera at five steps (the simulator's own renders)."""
    from PIL import Image, ImageDraw, ImageFont

    frames = D.MEDIA / "rim_frames"
    cams = ("agentview_left", "eye_in_hand")
    tiles = [[Image.open(frames / f"{attempt_id}_{k}_{cam}.jpg").convert("RGB") for k in range(5)] for cam in cams]
    w, h = tiles[0][0].size
    top = 40
    sheet = Image.new("RGB", (5 * w, 2 * h + top), "#faf8f5")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    for k, label in enumerate(STEP_LABELS):
        draw.text((k * w + 8, 8), label, fill="#1f2430", font=font)
        for r in range(2):
            sheet.paste(tiles[r][k], (k * w, top + r * h))
    sheet.save(dest)
