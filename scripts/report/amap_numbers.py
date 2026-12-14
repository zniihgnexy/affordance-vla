"""Every number the affordance-map report quotes, read from the slim inputs (or recomputed from the stored read-outs), with its source.

`numbers()` returns a dict of values; `table_rows()` the rows of the report's one table: (result, value, source, how it was checked).
"""

from __future__ import annotations

import amap_data as D
import numpy as np

MUGS = ("mug_4", "mug_5", "mug_7", "mug_8", "mug_9")


def numbers() -> dict:
    n, t = D.load_numbers(), D.load_template()
    mug, drawer = n["mug_handle_target_check"], n["drawer_handle_target_check"]
    tall = n["s4_0_variants"]["M_tall_thin"]["pooled"]
    cs = n["counterfactual_summary"]
    s52, s53 = n["scores_s5_2"]["cells"], n["scores_s5_3"]["cells"]
    rows = {c: D.load_readouts(c) for c in ("M_tall_thin", "M_seen")}
    truth = np.array([r["truth"] for r in rows["M_tall_thin"]])
    obj = np.array([D.to_object_frame(r, r["truth"]) for r in rows["M_tall_thin"]])
    ex = D.load_readouts("M_tall_thin")[0]
    return {
        "template_sources": len(t.meta["sources"]), "template_grasps": t.meta["grasps"],
        "mug_landing": mug["pooled"]["landing"], "mug_axis": mug["pooled"]["axis_deg"], "mug_grasps": mug["pooled"]["grasps"],
        "mug_per": {m: (mug["per_instance"][m]["landing"], mug["per_instance"][m]["axis_deg"]) for m in MUGS},
        "tall_landing": tall["landing"], "tall_axis": tall["axis_deg"], "tall_grasps": tall["grasps"],
        "drawer_landing": drawer["pooled"]["landing"], "drawer_axis": drawer["pooled"]["axis_deg"],
        "counts": {c: D.counts(r) for c, r in rows.items()},
        "angles": {c: D.readout_angles(r) for c, r in rows.items()},
        "median_err_cm": float(np.median([D.classify(r)[1] for r in rows["M_tall_thin"] if r["point"]])),
        "example_err_cm": D.classify(ex)[1],
        "image_head_hits": s52["M_tall_thin"]["summary"]["s32"]["counts"]["hit"],
        "point_head_hits": s53["M_tall_thin"]["summary"]["pointmap_main"]["counts"]["hit"],
        "b_geo_hits_file": s52["M_tall_thin"]["summary"]["b_geo"]["counts"]["hit"],
        "cf_mug": (cs["CoffeeSetupMug"]["kept"], cs["CoffeeSetupMug"]["tried"]),
        "cf_drawer": (cs["OpenDrawer"]["kept"], cs["OpenDrawer"]["tried"]),
        "swap_mug": (cs["CoffeeSetupMug"]["swap"]["kept"], cs["CoffeeSetupMug"]["swap"]["tried"]),
        "swap_drawer": (cs["OpenDrawer"]["swap"]["kept"], cs["OpenDrawer"]["swap"]["tried"]),
        "cf_by_variant": {k: (v["kept"], v["tried"]) for k, v in cs["CoffeeSetupMug"]["by_variant"].items()},
        "spread_cm": (100 * float(np.ptp(truth[:, 0])), 100 * float(np.ptp(truth[:, 1]))),
        "object_frame_std_cm": (100 * obj.std(0)).tolist(),
    }  # fmt: skip


def table_rows(v: dict) -> list[tuple[str, str, str, str]]:
    c, a = v["counts"], v["angles"]
    pct = lambda k, m=60: f"{k} / {m}"  # noqa: E731
    return [
        ("Template: source objects / demonstrated grasps", f"{v['template_sources']} mugs / {v['template_grasps']}", "section 26", "template file meta"),
        ("Mug template on the five held-out mugs: landing / closing-axis median", f"{v['mug_landing']:.3f} / {v['mug_axis']:.1f} deg ({v['mug_grasps']} grasps)", "section 26", "transfer check file"),
        ("Mug template on the stretched mug (0.8 x 0.8 x 1.3): landing / axis", f"{v['tall_landing']:.3f} / {v['tall_axis']:.1f} deg (below the 0.8 line)", "section 26 (record table, notebook report/experiments/2026-12-10_s4_1_category_review.ipynb)", "shape-variant check file"),
        ("Drawer template on held-out drawer handles: landing / axis", f"{v['drawer_landing']:.3f} / {v['drawer_axis']:.1f} deg (not passed)", "section 26", "transfer check file"),
        ("Depth-only read-out, stretched mug, 60 frames: hit <= 3 cm / offset / wrong", f"{c['M_tall_thin']['hit']} / {c['M_tall_thin']['offset']} / {c['M_tall_thin']['wrong']}", "section 28", "recounted from the 60 read-outs and truths; matches the scores file"),
        ("... closing axis / approach direction, median angle to truth", f"{a['M_tall_thin'][0]:.1f} / {a['M_tall_thin'][1]:.1f} deg", "section 28", "recomputed from the stored read-outs"),
        ("Depth-only read-out, unstretched mugs, 60 frames: hit / offset / wrong", f"{c['M_seen']['hit']} / {c['M_seen']['offset']} / {c['M_seen']['wrong']}", "section 28", "recounted"),
        ("Example #000: read-out point to true contact", f"{v['example_err_cm']:.1f} cm", "section 28", "stored read-out and truth"),
        ("A head learned from the image, stretched mug: hits of 60", pct(v["image_head_hits"]), "section 28", "scores file"),
        ("A head learned from the point cloud, stretched mug: hits of 60", pct(v["point_head_hits"]), "section 29", "scores file"),
        ("Retargeted grasps kept, mug / drawer (another grasp on the same handle)", f"{v['cf_mug'][0]} / {v['cf_mug'][1]} and {v['cf_drawer'][0]} / {v['cf_drawer'][1]}", "section 26", "counterfactual summary file"),
        ("Retargeted demonstrations kept, another instance of the category, mug / drawer", f"{v['swap_mug'][0]} / {v['swap_mug'][1]} and {v['swap_drawer'][0]} / {v['swap_drawer'][1]}", "section 26", "counterfactual summary file"),
        ("Of the 223 other-instance demonstrations, replayed successfully in a new process", "222 / 223", "section 26", "stated in the section; not recomputed here"),
        ("Improvement of a downstream learner trained on this data", "not measured", "-", "-"),
        ("Noise of a real depth sensor", "not tested", "-", "-"),
    ]  # fmt: skip
