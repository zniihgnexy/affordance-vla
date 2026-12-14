"""Data side of the rim sections of the affordance-map report (AFFO-81, sections 9-11): the rim template, its read-out from depth and the
simulator attempts. Everything here is plain numpy; the template geometry is `affordance_vla/affordance/mug_rim.py`.

Rim read-out from depth (section 10): the registration of section 3 fits the body (centre, radius, height, table height) to the observed
points; the template's rim ring (category z = 1, radius 1) is therefore at the height `z_table + ORIGIN_DZ_M + height_m` and the radius
`radius_m * RADIUS_RATIO`. The truth is the ring of the mug's true frame in the stored read-out rows: height `origin_z + 1 / scale_z` and radius
`1 / scale_x`. Both errors are recomputed from the stored rows (`rim_errors`) and from the example file (`registration_rim_example_000.json`).
"""

from __future__ import annotations

import json
from functools import lru_cache

import amap_data as D
import amap_figs_b as B
import ex000_data as X
import numpy as np
import yaml

from affordance_vla.affordance import mug_rim as rim

CONFIG = D.ROOT / "configs/affordance/mug_rim_v1.yaml"
RIM_SIM = D.INPUTS / "rim_sim"
SHAPE_ORDER = ("seen", "tall_thin", "short_wide", "tall_wide", "short_thin")
REASONS = ("ok", "arrival", "knocked", "not_lifted", "slipped", "error")  # `error`: the scene could not be built (no attempt was made)


def shapes() -> dict[str, tuple[float, float, float]]:
    """The five shapes of the registered configuration (object scale x, y, z), in the order of the figures."""
    cfg = yaml.safe_load(CONFIG.read_text())["shapes"]
    return {k: tuple(float(x) for x in cfg[k]) for k in SHAPE_ORDER}


# ------------------------------------------------------------------ rim read-out from depth (section 10)


def rim_from_fit(info: dict) -> dict:
    """Rim height (m, robot base frame) and radius (m) of a registration fit: the ring of the pasted template."""
    return {"height_m": info["z_table"] + B.ORIGIN_DZ_M + info["height_m"], "radius_m": info["radius_m"] * B.RADIUS_RATIO}


def rim_truth(row: dict) -> dict:
    """The true rim of a stored read-out row: the ring z = 1, radius = 1 of the true category frame."""
    return {"height_m": row["origin"][2] + 1.0 / row["scale"][2], "radius_m": 1.0 / row["scale"][0]}


def rim_errors(rows: list[dict]) -> dict:
    """Rim height / radius error (cm, read minus true) over the frames that have a body fit; the frames without one are counted."""
    used = [r for r in rows if r.get("fit") and "radius_m" in r["fit"]]
    got = [(rim_from_fit(r["fit"]), rim_truth(r)) for r in used]
    dh = np.array([100 * (a["height_m"] - t["height_m"]) for a, t in got])
    dr = np.array([100 * (a["radius_m"] - t["radius_m"]) for a, t in got])
    return {
        "frames": len(rows), "with_fit": len(got),
        "height_cm_median_abs": float(np.median(np.abs(dh))), "height_cm_max_abs": float(np.abs(dh).max()), "height_cm_mean": float(dh.mean()),
        "radius_cm_median_abs": float(np.median(np.abs(dr))), "radius_cm_max_abs": float(np.abs(dr).max()), "radius_cm_mean": float(dr.mean()),
        "true_radius_cm": float(100 * np.median([1 / r["scale"][0] for r in used])), "true_height_cm": float(100 * np.median([1 / r["scale"][2] for r in used])),
    }  # fmt: skip


def example_rim() -> dict:
    """Example `M_tall_thin` #000: the fitted rim, the true rim and the rim contact (the ring point opposite the handle) read from the template."""
    row = D.load_readouts("M_tall_thin")[0]
    info = X.pred("b_geo")["info"]
    origin, rot, scale = B.paste_frame(info)
    contact_cat = np.array([-rim.RIM_R, 0.0, rim.RIM_Z])  # the highest-scoring ring point: opposite the handle (azimuth 180 deg)
    contact = origin + (contact_cat / scale) @ rot
    t_origin, t_rows, t_scale = np.asarray(row["origin"]), np.asarray(row["axes"]), np.asarray(row["scale"])
    truth_contact = t_origin + (contact_cat / t_scale) @ t_rows
    fit, true = rim_from_fit(info), rim_truth(row)
    return {"fit": fit, "truth": true, "origin": origin, "rot": rot, "scale": scale, "contact": contact, "truth_contact": truth_contact,
            "t_origin": t_origin, "t_rows": t_rows, "t_scale": t_scale,
            "height_err_cm": 100 * (fit["height_m"] - true["height_m"]), "radius_err_cm": 100 * (fit["radius_m"] - true["radius_m"]),
            "contact_err_cm": 100 * float(np.linalg.norm(contact - truth_contact))}  # fmt: skip


# ------------------------------------------------------------------ the template file and its registration example (section 11)

TEMPLATE_FILE, REGISTRATION_FILE = "template_mug_rim.json", "registration_rim_example_000.json"
DECIMALS = 3


def rim_template_json() -> dict:
    """`affordance_map_template/v1`, `category:mug_rim`: the ring of 360 points (the whole template; the score is 0 near the handle)."""
    t = rim.rim_template()
    r = lambda a: np.round(np.asarray(a, float), DECIMALS).tolist()  # noqa: E731
    top = int(np.argmax(t.score))
    return {
        "schema": "affordance_map_template/v1", "kind": "category:mug_rim",
        "frame": {"origin": "centre of the base of the object body", "x": "towards the handle", "z": "up", "y": "z cross x",
                  "units": "x and y in body radii, z in body heights (same as category:mug_handle)"},
        "built_from": {"source_objects": 0, "demonstrated_grasps": 0,
                       "rule": f"ring at z = {rim.RIM_Z}, radius {rim.RIM_R}; score 0 within {rim.AVOID_DEG:.0f} deg of the handle, else (1 - cos phi) / 2; closing radial; approach down"},
        "fields": "points (N x 3), score (N, in [0, 1]), closing (N x 3 unit line, sign meaningless), approach (N x 3 unit, palm to fingertips)",
        "points_kept": f"all {len(t.score)} ring points",
        "peak": {"point": r(t.points[top]), "closing": r(t.closing[top]), "approach": r(t.approach[top])},
        "points": r(t.points), "score": r(t.score), "closing": r(t.closing), "approach": r(t.approach),
    }  # fmt: skip


def registration_rim_json() -> dict:
    """`affordance_map_registration/v1` for the rim of example `M_tall_thin` #000: the same frame as `registration_example_000.json`; the rim
    contact is the template's peak point `(-1, 0, 1)` placed in the world; the truth is the same point in the true frame."""
    e = example_rim()
    radial = (e["contact"] - e["origin"])[:2] / np.linalg.norm((e["contact"] - e["origin"])[:2])
    return {
        "schema": "affordance_map_registration/v1", "template": "category:mug_rim", "example": "M_tall_thin #000",
        "input": {"depth": "two depth views (224 x 224, metres), intrinsics K and camera pose T_base_cam of each view", "frame": "robot base, z up, metres",
                  "not_inputs": "object name, object pose, segmentation, the label"},  # fmt: skip
        "frame": {"origin_m": e["origin"].tolist(), "rotation_rows": e["rot"].tolist(), "scale": e["scale"].tolist(),
                  "doc": "category point = ((p_world - origin) @ rotation_rows.T) * scale"},  # fmt: skip
        "output": {"contact_m": e["contact"].tolist(), "approach": [0.0, 0.0, -1.0], "closing_axis": [*radial.tolist(), 0.0],
                   "rim_height_m": e["fit"]["height_m"], "rim_radius_m": e["fit"]["radius_m"],
                   "units": "metres / unit vectors, robot base frame (closing axis: horizontal, from the body's axis to the contact; a line)"},  # fmt: skip
        "truth": {"contact_m": e["truth_contact"].tolist(), "rim_height_m": e["truth"]["height_m"], "rim_radius_m": e["truth"]["radius_m"],
                  "frame": {"origin_m": e["t_origin"].tolist(), "rotation_rows": e["t_rows"].tolist(), "scale": e["t_scale"].tolist()},
                  "note": "from the simulator, not an input"},  # fmt: skip
    }


# ------------------------------------------------------------------ simulator attempts (section 11)


@lru_cache(maxsize=1)
def attempts() -> list[dict]:
    return json.loads((RIM_SIM / "attempts.json").read_text())


def per_shape(rows: list[dict]) -> dict[str, dict]:
    """Per shape: attempts, successes and the failure reasons, counted one attempt at a time from the records (success <=> reason 'ok')."""
    out = {s: {"attempts": 0, "success": 0, "reasons": dict.fromkeys(REASONS, 0)} for s in SHAPE_ORDER}
    for r in rows:
        o = out[r["shape"]]
        o["attempts"] += 1
        o["success"] += int(r["success"])
        o["reasons"][r["reason"]] += 1
        assert r["success"] == (r["reason"] == "ok"), r["id"]
    return out


def episodes_with_arrival_failure(rows: list[dict]) -> list[int]:
    """Source demonstrations whose attempts all failed (`arrival`: the hand did not reach the grasp pose in that scene)."""
    eps = sorted({r["episode"] for r in rows})
    return [e for e in eps if all(r["reason"] == "arrival" for r in rows if r["episode"] == e)]


def pick_figure_attempts(rows: list[dict]) -> dict[str, dict]:
    """The attempts of Figure 10 by a rule written before the run finished: the source demonstration where most of the five shapes have a
    successful attempt (ties: lowest episode); each shape takes its successful attempt of that episode (lowest seed), or, if it has none
    there, its successful attempt of the lowest episode; `sequence` is the `tall_thin` pick."""
    ok = [r for r in rows if r["success"]]
    eps = sorted({r["episode"] for r in rows})
    n_ok = {e: len({r["shape"] for r in ok if r["episode"] == e}) for e in eps}
    best = max(eps, key=lambda e: (n_ok[e], -e))
    out = {}
    for s in SHAPE_ORDER:
        cand = sorted((r for r in ok if r["shape"] == s), key=lambda r: (r["episode"] != best, r["episode"], r["seed"]))
        if cand:
            out[s] = cand[0]
    out["sequence"] = out.get("tall_thin") or next(iter(out.values()))
    return out
