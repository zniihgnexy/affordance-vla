"""The words of the added sections 8-12 of the affordance-map report (English; AFFO-81). Every number comes from `amap_numbers_b.numbers_b()`.

Same rule as `amap_text.py`: the report speaks only about the map; the sources are script paths and `EXPERIMENTS.md` section numbers.
"""

from __future__ import annotations

import amap_rim as R

FIGS = "media/affordance_map_report/figs"


def summary_b(v: dict) -> str:
    h, e, s = v["handle_demos"], v["rim_readout"], v["rim_sim"]
    t = e["M_tall_thin"]
    return f"""
## Added 2026-12-14: grasping the mug in more detail (sections 8-11)

- **The handle grasp is a low grasp on the handle.** {h['handle_grasps']} of the {h['demo_grasps']} demonstrated grasps touch the handle and {h['body_grasps']} the body wall; {h['lower_half_count']} of the {h['handle_grasps']} handle grasps ({100 * h['lower_half_share']:.0f} %)
  are in the lower half of the handle, the median is at {100 * h['t_median']:.0f} % of its height. The template, a sum of these grasps, inherits this preference (sections 8).
- **A second grasp type, the rim, as a template without demonstrations.** A ring at the top of the wall, away from the handle, approached from above and closed radially; it follows the mug's frame, so it moves with
  tall, short, fat and thin mugs (section 9). From two depth maps the rim height is read to within {t['height_cm_max_abs']:.2f} cm and the rim radius to within {t['radius_cm_max_abs']:.2f} cm at worst (stretched mug, {t['with_fit']} frames; section 10).
- **In the simulator** (CPU) the rim grasp lifted the mug in **{s['successes']} of {s['attempts']}** attempts ({', '.join(f"{k} {a} / {b}" for k, (a, b) in s['per_shape'].items())}); the failure reasons are counted
  in section 11. This is a check of a geometric template, not a learned grasp, and not a measurement of a downstream learner.
"""


def handle_grasp(v: dict) -> str:
    h = v["handle_demos"]
    lo, hi = h["t_quartiles"]
    return f"""
## 8. The handle grasp in detail

The handle map `category:mug_handle` was summed from {h['demo_grasps']} human teleoperated demonstrations on {h['mugs']} mugs, one grasp per demonstration (the first lifted grasp). Where do the fingers go?

- **On the handle or on the body.** The contact is the middle of the two fingertips. {h['handle_grasps']} contacts are on the handle (the region the read-out searches) and {h['body_grasps']} on the body wall next to it: the hand held the mug by the wall, not by the handle.
- **Low on the handle.** Measured on the handle of each mug (0 = its bottom end, 1 = its top end), {h['lower_half_count']} of {h['handle_grasps']} grasps ({100 * h['lower_half_share']:.0f} %) are in the lower half; median {h['t_median']:.2f}, quartiles {lo:.2f} to {hi:.2f},
  lowest {h['t_min']:.2f}, highest {h['t_max']:.2f}; {100 * h['below_third']:.0f} % are in the lowest third.
- **A pinch, not a wrap.** The two fingers of the parallel gripper close on the handle's thickness: median opening {h['hold_width_cm'][0]:.1f} cm (range {h['hold_width_cm'][1]:.1f} to {h['hold_width_cm'][2]:.1f} cm). In the four examples of Figure 7 the approach comes from outside the handle, the palm away from the cup.
- **The template inherits this.** The highest point of the handle template is at z = {v['template_peak_z']:.2f} body heights, below the middle of the handle ({h['z_handle_mid']:.2f}); the demonstrated contacts have a median z of {h['z_median']:.2f}. Inference: a person would more likely wrap the handle with several fingers or take the rim; that grasp is not in the data, so it is not in the template.

Figure 6 shows the contacts. Figure 7 shows the gripper at four of them, picked by a rule written before the figure was drawn: the lowest, the one nearest the median, the highest, and the median grasp of another mug.
"""


def rim_template(v: dict) -> str:
    g = v["rim_vs_frame"]
    return f"""
## 9. A second grasp type: the rim (a template without demonstrations)

No demonstration grasps the rim. The map's format does not need one: a template is a score field with a closing axis and an approach direction at each point, and it may be written down.
`category:mug_rim` is the geometric rule below, in the same category frame as the handle template (origin at the base centre, x towards the handle, z up, x and y in body radii, z in body heights); code in `mug_rim.py` of the repository's `affordance` package.

- **Where:** the ring at the top of the wall, z = 1, radius = 1 (360 points, one per degree).
- **Score:** 0 within 45 deg of the handle's side (a hand over the handle is in the way), otherwise (1 - cos phi) / 2 for the angle phi to the handle, so the point opposite the handle scores 1. On a surface, the score of the nearest ring point, falling linearly to 0 at 0.15 category units from the ring.
- **Closing axis:** horizontal and radial: one finger inside the cup and one outside, on the wall. **Approach:** straight down. The fingertips go 1.5 cm below the top of the wall.
- **Why it generalises by construction:** the ring is defined in the mug's own frame, so a taller mug has the ring higher, a wider one a larger ring. Against the real rims of the {g['mugs']} source mugs the ring's height is exact (largest gap {g['height_gap_cm_max_abs']:.2f} cm; the frame's height is the top of the wall) and its radius differs from the real rim's by {g['radius_gap_cm_median_abs']:.2f} cm (median; {g['radius_gap_cm_min']:+.2f} to {g['radius_gap_cm_max']:+.2f} cm).
  The tall, short, fat and thin mugs of Figure 8 are one mug (`mug_4`, not one of the 12 that built the handle template) stretched in its own frame by the factors in the labels.

**Not measured here:** whether this is where a person, or a better gripper, should grasp; and the template has no landing score because there is no demonstrated rim contact to land on.
"""


def rim_from_depth(v: dict) -> str:
    e = v["rim_readout"]
    t, m, x = e["M_tall_thin"], e["M_seen"], e["example"]
    return f"""
## 10. The rim from depth

Section 3's registration is reused as it is: the body circle fitted to the two depth maps gives the mug's axis, radius, height and the handle's side; the rim ring of the template is then at height `table + height` and radius `0.99 x fitted radius`, and the rim contact is the template's highest ring point, opposite the handle.
The truth is the same ring in the mug's true frame (the stored read-out rows: height `origin_z + 1 / scale_z`, radius `1 / scale_x`). Both errors are recomputed from the stored rows (`amap_rim.rim_errors`) and from the example file `registration_rim_example_000.json`.

| | frames with a body fit | rim height error, median / max of abs (cm) | rim radius error, median / max of abs (cm) | true rim radius / height (cm) |
|---|---|---|---|---|
| stretched mug (`M_tall_thin`) | {t['with_fit']} of {t['frames']} | {t['height_cm_median_abs']:.2f} / {t['height_cm_max_abs']:.2f} | {t['radius_cm_median_abs']:.2f} / {t['radius_cm_max_abs']:.2f} | {t['true_radius_cm']:.1f} / {t['true_height_cm']:.1f} |
| unstretched mugs (`M_seen`) | {m['with_fit']} of {m['frames']} | {m['height_cm_median_abs']:.2f} / {m['height_cm_max_abs']:.2f} | {m['radius_cm_median_abs']:.2f} / {m['radius_cm_max_abs']:.2f} | {m['true_radius_cm']:.1f} / {m['true_height_cm']:.1f} |

- Example `M_tall_thin` #000 (Figure 9): rim height error {x['height_err_cm']:+.3f} cm, rim radius error {x['radius_err_cm']:+.3f} cm (read minus true), rim contact {x['contact_err_cm']:.2f} cm from the true rim contact.
- **Two layers of error.** These errors are against the ring of the true *frame*. The real rim of a source mug differs from that ring in radius by up to about 0.5 cm (section 9), so a real rim contact can be that much farther off than the numbers above.
- The {t['frames'] - t['with_fit']} frame(s) with no body fit on the stretched mug have no rim; they are counted in the table, not in the errors.
"""


def rim_sim(v: dict) -> str:
    s = v["rim_sim"]
    rows = "\n".join(
        f"| {k} | {a} / {b} | " + " / ".join(str(s["reasons_per_shape"][k][r]) for r in R.REASONS[1:]) + " |" for k, (a, b) in s["per_shape"].items()
    )
    r = s["reasons"]
    dead = ", ".join(str(e) for e in s["episodes_all_arrival"]) or "none"
    return f"""
## 11. The rim grasp in the simulator (CPU)

**Setup (fixed before the registered run).** Source scenes are {s['episodes']} pretrain demonstrations of the same kitchen task (a mug on a counter), evenly spaced; in each the demonstration's mug is replaced by the same model stretched to one of five shapes
(`seen` 1 x 1 x 1, `tall_thin` 0.8 x 0.8 x 1.3, `short_wide` 1.25 x 1.25 x 0.75, `tall_wide` 1.2 x 1.2 x 1.3, `short_thin` 0.8 x 0.8 x 0.75) on the same counter spot; two yaw seeds (seed 0: as the demonstration placed it; seed 1: turned by a drawn yaw).
The rim template gives the grasp; the arm follows a scripted path (above the rim, straight down onto the wall, then the demonstration's own lift and carry), the base, torso and gripper commands are the demonstration's. The parameters are in `configs/affordance/mug_rim_v1.yaml`, committed before the first registered attempt (commit, config and attempt times are in `run_times.json`: commit 21:14, registered config 21:20, first attempt 21:21, last 21:55, Beijing time; the twelve pilot files are dated 21:15 to 21:18).
**Success** = the mug rose at least 5 cm and the grasped rim point is within 3 cm of the grasp centre at the step where the demonstration opens the gripper. Failure reasons, in this order: `arrival` (the hand did not reach the grasp pose), `knocked` (the mug moved or tilted before the gripper closed), `not_lifted`, `slipped` (rose, then was not in the hand); and `error`: the simulator could not build the scene with the stretched mug (no grasp was tried).
Every attempt is recorded (`attempts.json`, one record each) and the counts below are recounted from those records in pure Python.

**Disclosure.** Twelve pilot attempts (scenes 0 and 9) were run before the registered run, and they found one mistake in the script's outcome rule (it compared the mug's origin with the hand, which is wrong for tall mugs); the rule now compares the grasped rim point. No parameter was tuned for the success rate.

| shape | successes / attempts | failures: arrival / knocked / not lifted / slipped / scene error |
|---|---|---|
{rows}
| **all** | **{s['successes']} / {s['attempts']}** | {r['arrival']} / {r['knocked']} / {r['not_lifted']} / {r['slipped']} / {r['error']} |

- Failures by reason over all {s['attempts']} attempts: `arrival` {r['arrival']}, `knocked` {r['knocked']}, `not_lifted` {r['not_lifted']}, `slipped` {r['slipped']}, `error` {r['error']}.
- `arrival` is the largest failure ({r['arrival']} of {s['attempts']}): the scripted hand did not get to the grasp pose in that scene. In scene(s) {dead} every attempt failed this way, whatever the shape. Counting only the {s['reached']} attempts where the hand reached the grasp pose (not `arrival`, not `error`): {s['successes']} succeeded
  ({100 * s['successes'] / s['reached']:.0f} %); this recount was made after the run and is not a registered rate.
- `slipped` is the second ({r['slipped']}): the mug rose and was not in the hand at the release step. **Not analysed:** why it slipped. The {r['error']} `error` attempts are all in scene 61 (the stretched wide mugs do not fit that counter spot).
- Success is similar across the five shapes ({', '.join(f"{a} of {b}" for a, b in s['per_shape'].values())}); no shape fails completely. With 48 attempts per shape, differences of a few attempts between shapes are not resolved (inference).
- The simulator's own task check (`_check_success`, the coffee-setup task) was true in {s['task_success']} of {s['attempts']} attempts; the carry after the grasp is the demonstration's own path, not planned for this mug, so this is not a result.

**Not measured:** a real gripper, a real mug, a wet or lipped rim; whether the rim grasp is better than the handle grasp for any downstream use.
"""


def files_b() -> str:
    return """
## 12. The added files and numbers

- `template_mug_rim.json` (schema `affordance_map_template/v1`, kind `category:mug_rim`, same fields as the handle template; 360 ring points; `built_from` says 0 demonstrated grasps and gives the rule).
- `registration_rim_example_000.json` (schema `affordance_map_registration/v1`): the frame fitted to example #000, the rim contact read from the template (the point (-1, 0, 1) of the template placed in the world), and the true rim contact in the true frame.
- The cell in section 6 reads both templates and both registrations with the standard library and draws the 200 highest-scoring points of each in the world with the read and the true contact.

Numbers added in sections 8-11 (nothing above is changed). "Recounted" = recomputed here from stored inputs in `media/affordance_map_report/inputs/`.
"""


CAPTIONS_B = {
    "fig6": "Look at: the colour is the height on the handle; the dots crowd below the grey middle plane (blue-green = low), and the dark crosses are grasps on the body wall.",
    "fig7": "Look at: in each panel the two fingertips (red) sit on the handle's thin part, with the palm outside; compare how far down the handle they are across the four panels.",
    "fig8": "Look at: the purple ring moves with each mug (higher on the tall ones, wider on the fat ones) and the rim contact (green) is always opposite the handle; the orange diamond shows the very different place where the handle template grasps.",
    "fig9": "Look at: the blue ring (fitted from depth) lies on the green dashed ring (the truth) within a fraction of a millimetre; the red cross is the contact read from the map.",
    "fig10": "Look at: in every shape the two fingers straddle the wall (one inside the cup, one outside) and the mug is already off the counter; one attempt per shape picked by a rule.",
    "seq": "Look at: top row, a side camera; bottom row, the wrist camera. The hand comes down on the rim, closes, and carries the mug to the end of the attempt.",
}
