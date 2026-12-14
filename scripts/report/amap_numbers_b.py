"""Numbers of the added sections 8-12 of the affordance-map report (AFFO-81), each recomputed from stored inputs, with their table rows.

`numbers_b()` is merged into `numbers.json` under new keys only (`handle_demos`, `rim_readout`, `rim_vs_frame`, `rim_sim`); the AFFO-79 keys are untouched.
"""

from __future__ import annotations

import amap_data as D
import amap_handle as H
import amap_rim as R
import numpy as np

RIM_BAND_M, RIM_RADIUS_LIMIT = 0.004, 1.3  # the wall-top band of a surface (metres) and the farthest horizontal reach (body radii) that is not the handle


def rim_vs_frame() -> dict:
    """The template's ring (category z = 1, radius 1) against the real rim of the 12 mugs that built the handle template: the top of the wall
    is the frame's height by construction; the rim radius is the median horizontal distance of the top band of the surface, against the frame's
    radius (the median distance of the whole surface)."""
    d = H.load()
    first = {}
    for r in d["rows"]:
        first.setdefault(r["mug"], r)
    gaps, top = [], []
    for mug, r in first.items():
        s = d["surfaces"][mug].astype(float)
        xy = np.linalg.norm(s[:, :2], axis=1)
        band = (s[:, 2] >= s[:, 2].max() - RIM_BAND_M) & (xy < RIM_RADIUS_LIMIT * r["body_radius_m"])
        gaps.append(100 * (float(np.median(xy[band])) - r["body_radius_m"]))
        top.append(100 * (float(s[:, 2].max()) - r["body_height_m"]))
    gaps = np.array(gaps)
    return {"mugs": len(first), "radius_gap_cm_median_abs": float(np.median(np.abs(gaps))), "radius_gap_cm_min": float(gaps.min()), "radius_gap_cm_max": float(gaps.max()),
            "height_gap_cm_max_abs": float(np.abs(top).max())}  # fmt: skip


def rim_sim() -> dict:
    rows = R.attempts()
    ps = R.per_shape(rows)
    dead = R.episodes_with_arrival_failure(rows)
    reach = [r for r in rows if r["episode"] not in dead]
    reasons = {k: sum(p["reasons"][k] for p in ps.values()) for k in R.REASONS}
    return {
        "attempts": len(rows), "successes": sum(p["success"] for p in ps.values()), "per_shape": {s: (p["success"], p["attempts"]) for s, p in ps.items()},
        "reasons": reasons, "reasons_per_shape": {s: p["reasons"] for s, p in ps.items()}, "episodes": len({r["episode"] for r in rows}),
        "episodes_all_arrival": dead, "attempts_reachable": len(reach), "successes_reachable": sum(r["success"] for r in reach),
        "reached": len(rows) - reasons["arrival"] - reasons["error"], "task_success": sum(bool(r.get("task_success")) for r in rows), "picks": {k: v["id"] for k, v in R.pick_figure_attempts(rows).items()},
    }  # fmt: skip


def numbers_b() -> dict:
    return {
        "handle_demos": H.numbers(), "template_peak_z": float(D.template_peak(D.load_template())["point"][2]),
        "rim_readout": {"M_tall_thin": R.rim_errors(R.D.load_readouts("M_tall_thin")), "M_seen": R.rim_errors(R.D.load_readouts("M_seen")),
                        "example": {k: v for k, v in R.example_rim().items() if k.endswith("_cm")}},  # fmt: skip
        "rim_vs_frame": rim_vs_frame(), "rim_sim": rim_sim(),
    }


def table_rows_b(v: dict) -> list[tuple[str, str, str, str]]:
    h, e, s, g = v["handle_demos"], v["rim_readout"], v["rim_sim"], v["rim_vs_frame"]
    t, m = e["M_tall_thin"], e["M_seen"]
    shape = ", ".join(f"{k} {a} / {b}" for k, (a, b) in s["per_shape"].items())
    return [
        ("Demonstrated handle grasps: all / on the handle / on the body wall", f"{h['demo_grasps']} / {h['handle_grasps']} / {h['body_grasps']} ({h['mugs']} mugs)", "report section 8", "recounted from the 103 grasp records"),
        ("... of the handle grasps, in the lower half of the handle; median height on the handle", f"{h['lower_half_count']} of {h['handle_grasps']} ({100 * h['lower_half_share']:.0f} %); {100 * h['t_median']:.0f} %", "report section 8", "recounted"),
        ("Rim read-out from depth, stretched mug (59 frames with a fit): height / radius error, median (max) of the absolute error", f"{t['height_cm_median_abs']:.2f} ({t['height_cm_max_abs']:.2f}) / {t['radius_cm_median_abs']:.2f} ({t['radius_cm_max_abs']:.2f}) cm", "report section 10", "recomputed from the stored fits and truth frames"),
        ("Rim read-out from depth, unstretched mugs (60 frames): height / radius error, median (max) of the absolute error", f"{m['height_cm_median_abs']:.2f} ({m['height_cm_max_abs']:.2f}) / {m['radius_cm_median_abs']:.2f} ({m['radius_cm_max_abs']:.2f}) cm", "report section 10", "recomputed"),
        ("Template ring against the real rim of the 12 source mugs: radius gap, median absolute gap (range)", f"{g['radius_gap_cm_median_abs']:.2f} ({g['radius_gap_cm_min']:+.2f} to {g['radius_gap_cm_max']:+.2f}) cm", "report section 10", "recomputed from the 12 surfaces"),
        ("Rim grasps in the simulator: successes / attempts", f"{s['successes']} / {s['attempts']} ({s['episodes']} source scenes x 5 shapes x 2 yaw seeds)", "report section 11", "recounted from the attempt records"),
        ("... per shape", shape, "report section 11", "recounted"),
        ("... failure reasons: arrival / knocked / not lifted / slipped / scene error", f"{s['reasons']['arrival']} / {s['reasons']['knocked']} / {s['reasons']['not_lifted']} / {s['reasons']['slipped']} / {s['reasons']['error']}", "report section 11", "recounted"),
        ("Rim grasps, only attempts where the hand reached the grasp pose: successes / attempts", f"{s['successes']} / {s['reached']}", "report section 11", "recounted; an analysis added after the run, not a registered rate"),
    ]
