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


def fig_sim_grasps() -> go.Figure:
    """Figure 10: for each shape one successful attempt (the pick rule of `amap_rim.pick_figure_attempts`), the gripper at the closing
    command, in the world frame of the simulator, each mug moved to its own slot and turned so that the grasp is on the left."""
    picks = R.pick_figure_attempts(R.attempts())
    fig = go.Figure()
    for k, shape in enumerate(R.SHAPE_ORDER):
        first = k == 0
        row, col = divmod(k, 3)
        shift = np.array([(col - ((3 if row == 0 else 2) - 1) / 2) * E.SLOT_X, (0.5 - row) * E.SLOT_Y, 0.0])
        if shape not in picks:
            continue
        att = picks[shape]
        m = load_moment(att["id"])
        pose = m["mug_pose"]
        surf = m["surface_body"].astype(float) @ pose[:3, :3].T + pose[:3, 3]
        centre, rot, opening = E.rim_grasp_frame(m)
        floor = np.array([surf[:, 0].mean(), surf[:, 1].mean(), surf[:, 2].min()])
        radial = centre[:2] - floor[:2]
        a = np.pi - np.arctan2(radial[1], radial[0])  # the grasp to -x, the handle side to +x
        c, s = np.cos(a), np.sin(a)
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        move = lambda p: (np.atleast_2d(p) - floor) @ turn.T + shift  # noqa: E731
        grey = F.points(move(surf), "mug surface", F.GREY, 2.2)
        grey.marker.opacity, grey.showlegend, grey.legendgroup = 0.5, first, "surface"
        fig.add_trace(grey)
        cw, rw = move(centre)[0], turn @ rot
        for mesh in FD.gripper(cw, rw, opening, showlegend=first):
            fig.add_trace(mesh)
        tips = np.array([cw - 0.5 * (opening + 2 * FD.FINGER_HALF_M[0]) * rw[:, 0], cw + 0.5 * (opening + 2 * FD.FINGER_HALF_M[0]) * rw[:, 0]])
        tp = F.points(tips, "fingertips", "#d7301f", 7, "circle", {"color": "black", "width": 1})
        tp.showlegend, tp.legendgroup = first, "tips"
        fig.add_trace(tp)
        for tr in F.approach_arrow(cw, rw[:, 2], 0.045, first):
            fig.add_trace(tr)
        lab = F.points([[shift[0], shift[1] - 0.085, 0.0]], "", "rgba(0,0,0,0)", 1, mode="text",
                       text=[f"<b>{shape}</b> {att['id'].split('_')[0]} seed {att['seed']}<br>lifted {100 * att['lift_peak_m']:.0f} cm, in hand at release<br>({100 * att['rim_to_hand_at_release_m']:.1f} cm from the grasp centre)"])  # fmt: skip
        lab.showlegend = False
        fig.add_trace(lab)
    ok = R.per_shape(R.attempts())
    tally = "  ".join(f"{s} {ok[s]['success']}/{ok[s]['attempts']}" for s in R.SHAPE_ORDER)
    F.layout(fig, "Figure 10. A rim grasp in the simulator, one success per shape",
             f"the gripper 15 steps after the closing command (the mug is held), fingertips on the wall (inside and outside the cup), handle to the right<br>"
             f"one attempt per shape chosen by a rule (section 11), not by looks<br>"
             f"successes / attempts over all {len(R.attempts())} registered attempts: {tally}",
             "m", {"x": 0.0, "y": -0.8, "z": 0.9}, 1100, axes=False)  # fmt: skip
    fig.update_scenes(xaxis_range=[-0.25, 0.25], yaxis_range=[-0.26, 0.22], zaxis_range=[-0.01, 0.2])
    return fig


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
