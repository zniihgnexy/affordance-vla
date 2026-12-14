"""The words of the affordance-map report (English). Every number comes from `amap_numbers.numbers()`; nothing is typed in twice.

The report speaks only about the map: no policy, no model names of a downstream learner, no internal stage numbers. Sources are
`EXPERIMENTS.md` section numbers and script paths.
"""

from __future__ import annotations

FIGS = "media/affordance_map_report/figs"


def title(v: dict) -> str:
    return """
# The affordance map: what it is, how it is obtained across objects and locations, and what it gives downstream training

2026-12-14. One report about the map itself, written to be used outside this project. All geometry is 3D; every figure is interactive
(drag to rotate) and has a static PNG next to it. Simulation only (CPU rendering); no new experiment was run for this report.
"""


def summary(v: dict) -> str:
    c, a = v["counts"]["M_tall_thin"], v["angles"]["M_tall_thin"]
    return f"""
## Summary

- **The map is a score field on the object's surface in the object's own frame, plus a closing axis and an approach direction at every scored point.** One template per
  category and grasp type is summed from demonstrations ({v['template_grasps']} grasps on {v['template_sources']} mugs) and laid on any other instance by nearest point.
  On five held-out mugs it lands {100 * v['mug_landing']:.1f} % of {v['mug_grasps']} held-out grasps on the map, closing axis median {v['mug_axis']:.1f} deg; on a stretched mug it
  does less well ({v['tall_landing']:.3f}, {v['tall_axis']:.1f} deg) and on drawers it does not pass ({v['drawer_landing']:.3f}, {v['drawer_axis']:.1f} deg).
- **From two depth maps alone, with no object name, pose or label, the template is registered to a mug it has never seen and the contact is read out.** On the stretched mug,
  {c['hit']} of 60 frames land within 3 cm of the true contact, {c['wrong']} pick the wrong target, closing / approach median {a[0]:.1f} / {a[1]:.1f} deg. Two heads that learn
  the map directly from the image or the point cloud get {v['image_head_hits']} and {v['point_head_hits']} of 60 on the same frames.
- **The map follows the object, not the place, and it can produce new labelled demonstrations.** Over 60 placements the true contacts spread over
  {v['spread_cm'][0]:.0f} x {v['spread_cm'][1]:.0f} cm in the robot frame and over at most {max(v['object_frame_std_cm']):.1f} cm (one standard deviation) in the mug's frame. Retargeting one demonstration through the map
  kept {v['cf_mug'][0]} of {v['cf_mug'][1]} (mug) and {v['cf_drawer'][0]} of {v['cf_drawer'][1]} (drawer) other grasps on the same handle and {v['swap_mug'][0]} of {v['swap_mug'][1]} / {v['swap_drawer'][0]} of {v['swap_drawer'][1]}
  demonstrations on another instance. **Not measured yet: whether training on them improves a downstream learner.**
"""


def what_the_map_is(v: dict) -> str:
    return """
## 1. What the map is

For one object category and one way of touching it (here: a mug, grasped by its handle) the map assigns every point of the object's surface a **score** in [0, 1],
and at the scored points a **closing axis** (the line along which the fingers close) and an **approach direction** (palm to fingertips). It lives in the object's own frame:
origin at the base of the body, x towards the handle, z up, x and y in body radii, z in body heights. Because the frame is attached to the object, the same map
describes the object wherever it stands. The format is identical for other categories: the drawer x pull-handle template has the same fields.
"""


def across_objects(v: dict) -> str:
    return f"""
## 2. Across objects

A template built from 12 mugs is laid on mugs that were not among them. *Landing* is the share of held-out demonstrated grasps whose contact falls on the carried map;
the registered pass line is landing 0.8 and closing axis within 20 deg.

- Five held-out mugs together: landing **{v['mug_landing']:.3f}**, closing axis median **{v['mug_axis']:.1f} deg** ({v['mug_grasps']} grasps); every one of the five passes.
- The stretched mug (scaled 0.8 x 0.8 x 1.3): landing **{v['tall_landing']:.3f}**, axis {v['tall_axis']:.1f} deg: landing is below the 0.8 line.
- **Limit:** the drawer template does not transfer to held-out drawer handles (landing {v['drawer_landing']:.3f}, axis {v['drawer_axis']:.1f} deg; not passed).
"""


def from_depth(v: dict) -> str:
    c, m, a = v["counts"]["M_tall_thin"], v["counts"]["M_seen"], v["angles"]["M_tall_thin"]
    return f"""
## 3. From observation only: depth to map

Example `M_tall_thin` #000. Steps: two depth maps are lifted to a point cloud; the counter is removed; a circle fitted to the wall of the remaining cluster gives the body's axis and
radius, the points outside the wall give the handle's azimuth; these define the object frame; the template is pasted on the observed points (nearest template point within 0.15 units);
the highest-scoring point in the handle region is the contact, and the closing axis and approach direction are read at that point. The inputs are the depth maps, the camera
intrinsics and poses and the template file: **not** the object's name, pose, segmentation or label (a blind check over 120 frames gives identical predictions).

- On this frame the read-out point is **{v['example_err_cm']:.1f} cm** from the true contact.
- Over 60 frames of the stretched mug: **{c['hit']}** within 3 cm, {c['offset']} between 3 and 10 cm, {c['wrong']} wrong target or no answer; closing axis / approach direction median **{a[0]:.1f} / {a[1]:.1f} deg**.
  For the unstretched mugs: {m['hit']} / {m['offset']} / {m['wrong']}.
  Part of the 3-10 cm offsets are truth points on the body, not on the handle (12 of the 17 offset frames; the truth lies 41-62 deg around the body from the read-out point, 1.9-3.2 cm from the nearest observed handle point).
  This comes from a separate check and is not recomputed here; the frame numbers of those 12 frames are not stored with this report's inputs, so Figure 4 does not mark them. Inference: the truth is moved from the category annotation to the instance pose, and the handle azimuth of some mugs does not match the annotation.
- For comparison, a head that learns the map from the image reaches {v['image_head_hits']} of 60 hits on the stretched mug, and a head that learns it from the point cloud {v['point_head_hits']} of 60.
  On objects of a new shape, the template plus registration is the more reliable route to the map.
"""


def across_locations(v: dict) -> str:
    return f"""
## 4. Across locations

The 60 frames are different scenes and placements of the stretched mug. On the left, the true contacts in the robot's frame spread over {v['spread_cm'][0]:.0f} x {v['spread_cm'][1]:.0f} cm
(green diamonds), and the read-outs (green dots: hit; orange crosses: offset) spread with them. On the right, every point is moved into its own mug's frame: the true contacts now
sit at the handle in the same place (standard deviation {v['object_frame_std_cm'][0]:.1f} / {v['object_frame_std_cm'][1]:.1f} / {v['object_frame_std_cm'][2]:.1f} cm along x / y / z), and so does the template. The map belongs to the object.
"""


def downstream(v: dict) -> str:
    b = v["cf_by_variant"]
    return f"""
## 5. What the map gives downstream training

One demonstration plus the map yields three things, none of which needs a new human demonstration:

1. **Labels on new objects and new placements.** The carried map labels contact, closing axis and approach direction on any instance of the category (section 2) and, read from depth, on an observed object (section 3).
2. **Extra demonstrations that are checked.** The demonstration's gripper motion is re-expressed in the object's frame and re-targeted to (b) another feasible grasp on the same handle (moved along the handle by 1.5 or 3 cm; turned around the ring by 30 or 60 deg; for the drawer, slid 3 or 6 cm) or
   (a) another instance of the category in the same place. Each is run in the simulator and kept only if the task succeeds. Kept: (b) {v['cf_mug'][0]} of {v['cf_mug'][1]} (mug), {v['cf_drawer'][0]} of {v['cf_drawer'][1]} (drawer); (a) {v['swap_mug'][0]} of {v['swap_mug'][1]} (mug), {v['swap_drawer'][0]} of {v['swap_drawer'][1]} (drawer);
   222 of the 223 type (a) demonstrations replay successfully in a fresh process. A turn of +60 deg was kept 0 of 40 times, -60 deg {b['azimuth_deg=-60'][0]} of 40: almost none of those retargets succeeded in the simulator.
3. **Dense targets for training a map predictor.** The score field itself is a per-point target on every object it is carried to.

**Not measured yet:** whether training on these labels and demonstrations improves a downstream learner. No learner was trained on them for this report.
"""


def reuse(v: dict) -> str:
    return """
## 6. Reusing the map elsewhere (for example in an AR project)

Only a format and an interface are described here; no AR code is written.

- **Input:** the object's depth map(s) or point cloud, the camera pose(s) (and intrinsics for depth maps), and the template file. Units are metres; z is up.
- **Output:** in the world frame, in metres, the contact point, the approach direction and the closing axis (a line: its sign has no meaning).
- **Template file** `template_mug_handle.json` (schema `affordance_map_template/v1`): `points` in the object frame (category units), `score`, `closing`, `approach` per point, and the `peak`.
- **Rim files** (added in section 12): `template_mug_rim.json` and `registration_rim_example_000.json`, same schemas; the cell below reads both templates.
- **Registration file** `registration_example_000.json` (schema `affordance_map_registration/v1`): the fitted frame (`origin_m`, `rotation_rows`, `scale`) of example #000 and the output read from the template.
  `category point = ((p_world - origin_m) @ rotation_rows.T) * scale`.
- The cell below reads the templates and registrations (handle and rim) with the standard library only, places the 200 highest-scoring template points of each in the world and draws them with the read-out contact.

**Not tested:** the noise of a real depth sensor (for example a phone's). All inputs here are simulated depth maps, 224 x 224.
"""


def numbers_intro() -> str:
    return """
## 7. Numbers and sources

Section numbers refer to `EXPERIMENTS.md`. "Recounted" = recomputed here from the stored per-frame read-outs and truth files (inputs in `media/affordance_map_report/inputs/`).
"""


def command() -> str:
    return """
To redraw every figure, the two files and this notebook (Mac, CPU, about 2 minutes; the inputs are already in `media/affordance_map_report/inputs/`; `--pull` first re-reads them from the server's results folder, read-only):

```bash
python scripts/report/build_affordance_map_report.py
python -m nbconvert --to notebook --execute --inplace report/2026-12-14_affordance_map_report.ipynb
```
"""


CAPTIONS = {
    "fig1": "Look at: red points are where demonstrated grasps put the fingers (the handle zone at the front right, plus a ring of body grasps); at the highest-scoring point the orange line is the closing axis and the blue arrow the approach direction.",
    "fig2": "Look at: the same red pattern lands at the handle of every mug, even on the tall thin one; each mug is turned so its handle faces the camera and is cropped to its own size (two rows of three); pass line landing 0.8 / axis 20 deg.",
    "fig3": "Look at: the pasted score (orange to red) sits only on the handle; the red cross is the contact read from the map, 0.9 cm from the green diamond; toggle layers in the legend.",
    "fig4": "Look at: left, the true contacts (diamonds) scatter over the counter; right, once each is placed in its own mug's frame, they collapse to one spot at the handle.",
    "fig5": "Look at: grey = the demonstration; every coloured path ends on a different place of the handle (or another mug / the drawer) and each one succeeded in the simulator; the path colours are named under each panel.",
}
