"""The two files other projects can use (AFFO-79): the category template, and the registration of one observed mug.

`template_mug_handle.json`   schema `affordance_map_template/v1`: the score field of mug x grasp handle in the object's own frame.
`registration_example_000.json`  schema `affordance_map_registration/v1`: where that frame sits in the world for one observed mug
                              (example `M_tall_thin` #000), and the contact, approach and closing axis read from the template.

Both are plain JSON, metres and unit vectors. `READER` is the 30-line pure-Python reader shown in the notebook; `tests/test_affordance_map_report.py`
runs it.
"""

from __future__ import annotations

import json
from pathlib import Path

import amap_data as D
import amap_figs_b as B
import amap_rim as RIM
import ex000_data as X
import numpy as np

TEMPLATE_FILE, REGISTRATION_FILE = "template_mug_handle.json", "registration_example_000.json"
MIN_SCORE, DECIMALS = 0.05, 3  # template points kept in the file: score >= MIN_SCORE (the rest is surface without demonstrated contact)

FRAME_DOC = {
    "origin": "centre of the base of the object body",
    "x": "towards the handle", "z": "up", "y": "z cross x",
    "units": "x and y in body radii, z in body heights (a point in metres is p_cat / scale rotated back: see `to_world`)",
}  # fmt: skip

READER = '''\
import json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def to_world(reg, p):  # template point (category units) -> metres, robot base frame: o + R^T (p / scale)
    o, rows, scale = reg["frame"]["origin_m"], reg["frame"]["rotation_rows"], reg["frame"]["scale"]
    q = [p[i] / scale[i] for i in range(3)]
    return [o[j] + sum(rows[i][j] * q[i] for i in range(3)) for j in range(3)]

fig = plt.figure(figsize=(11, 5))
pairs = (("template_mug_handle.json", "registration_example_000.json", "tab:red"),
         ("template_mug_rim.json", "registration_rim_example_000.json", "tab:purple"))
for k, (tpl_file, reg_file, color) in enumerate(pairs):
    tpl, reg = json.load(open(tpl_file)), json.load(open(reg_file))
    top = sorted(range(len(tpl["score"])), key=lambda i: -tpl["score"][i])[:200]  # the 200 highest-scoring template points
    world = [to_world(reg, tpl["points"][i]) for i in top]
    read, true = reg["output"]["contact_m"], reg["truth"]["contact_m"]
    err_cm = 100 * math.dist(read, true)
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ax.scatter(*zip(*world), s=8, c=color, label=tpl["kind"] + ": top-200, placed in the world")
    ax.scatter(*read, marker="x", s=80, c="k", label=f"contact read out ({err_cm:.1f} cm from true)")
    ax.scatter(*true, marker="D", s=40, c="tab:green", label="true contact")
    zl = ax.get_zlim(); ax.set_zlim(sum(zl) / 2 - 0.03, sum(zl) / 2 + 0.03); ax.set_aspect("equal")  # 6 cm of z, metres on all axes
    ax.legend(fontsize=6)
    print(tpl["kind"], len(world), "template points placed; contact", [round(v, 3) for v in read], "error", round(err_cm, 2), "cm")
fig.savefig("reader_check.png", dpi=120)
'''


def template_json() -> dict:
    t = D.load_template()
    keep = t.score >= MIN_SCORE
    r = lambda a: np.round(np.asarray(a, float), DECIMALS).tolist()  # noqa: E731
    peak = D.template_peak(t)
    return {
        "schema": "affordance_map_template/v1", "kind": "category:mug_handle", "frame": FRAME_DOC,
        "built_from": {"source_objects": len(t.meta["sources"]), "demonstrated_grasps": t.meta["grasps"]},
        "fields": "points (N x 3), score (N, in [0, 1]), closing (N x 3 unit line, sign meaningless), approach (N x 3 unit, palm to fingertips)",
        "points_kept": f"score >= {MIN_SCORE}: {int(keep.sum())} of {len(keep)}",
        "peak": {"point": r(peak["point"]), "closing": r(peak["closing"]), "approach": r(peak["approach"])},
        "points": r(t.points[keep]), "score": r(t.score[keep]), "closing": r(t.closing[keep]), "approach": r(t.approach[keep]),
    }  # fmt: skip


def registration_json() -> dict:
    info = X.pred("b_geo")["info"]
    origin, rot, scale = B.paste_frame(info)
    grasp = X.pred("b_geo")["record"]["grasps"][0]
    point, truth = np.asarray(grasp["point"], float), X.truth_point()
    return {
        "schema": "affordance_map_registration/v1", "template": "category:mug_handle", "example": "M_tall_thin #000",
        "input": {"depth": "two depth views (224 x 224, metres), intrinsics K and camera pose T_base_cam of each view",
                  "frame": "robot base, z up, metres", "not_inputs": "object name, object pose, segmentation, the label"},  # fmt: skip
        "fit": {"body_centre_xy_m": info["centre_xy"], "body_radius_m": info["radius_m"], "body_height_m": info["height_m"],
                "table_z_m": info["z_table"], "handle_azimuth_rad": info["azimuth_rad"], "handle_points": info["handle_points"]},  # fmt: skip
        "frame": {"origin_m": origin.tolist(), "rotation_rows": rot.tolist(), "scale": scale.tolist(),
                  "doc": "category point = ((p_world - origin) @ rotation_rows.T) * scale"},  # fmt: skip
        "output": {"contact_m": point.tolist(), "approach": grasp["approach"], "closing_axis": grasp["closing"],
                   "units": "metres / unit vectors, robot base frame", "closing_axis_note": "a line: its sign has no meaning"},  # fmt: skip
        "truth": {"contact_m": truth.tolist(), "note": "from the simulator, not an input"},
    }


def write_all(out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, data in ((TEMPLATE_FILE, template_json()), (REGISTRATION_FILE, registration_json()), (RIM.TEMPLATE_FILE, RIM.rim_template_json()),
                       (RIM.REGISTRATION_FILE, RIM.registration_rim_json())):
        paths[name] = out / name
        paths[name].write_text(json.dumps(data, separators=(",", ":")) if name.startswith("template_") else json.dumps(data, indent=1))
    return paths
