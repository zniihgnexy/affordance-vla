"""The 103 demonstrated mug-handle grasps in the mug's own frame (AFFO-81; server, CPU only, reads the NAS, writes
one new folder).

For every grasp of the 12 pretrain mugs that built the category template (the first lifted grasp of each episode and
mug): where
the fingertips were, in the mug's upright metric frame (origin at the centre of the base, x towards the handle, z
up, metres) and in the
template's category frame (x, y in body radii, z in body heights, handle length aligned as in the template). Nothing
is re-fitted.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/handle_demo_grasps.py --out $W/runs/affordance_map_report/handle_demos_v1

Writes `grasps.json` (one row per grasp) and `mugs.npz` (a 1500-point surface per mug, metric upright frame). Fails
if the grasp
count of a mug does not match `affordance_vla.sim.rc365_category_data.mug_sources` (the build of the template).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from affordance_vla.affordance import category as cat
from affordance_vla.plan import handle_align as align
from affordance_vla.sim import rc365_category_data as data

DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
SURFACE_POINTS = 1500
SEED = 0
HANDLE_ZONE_Y = (
    0.6  # |y| of the category frame below this and x beyond HANDLE_X0: the handle (the read-out's own region)
)


def episode_order(extract: Path, split: str, category: str) -> list[tuple[str, int, int]]:
    """(instance, episode, step) of every grasp in the order `mug_sources` builds them (episode order, then event
    order)."""
    rows = []
    for p in sorted((extract / "episodes").glob(f"{split}_*.json")):
        r = json.loads(p.read_text())
        seen = set()
        for e in r["events"]:
            if (
                e["kind"] != "object"
                or e["category"] != category
                or e["lift_m"] < data.MIN_LIFT_M
                or e["object"] in seen
            ):
                continue
            seen.add(e["object"])
            rows.append((e["instance"], int(r["episode"]), int(e["step"])))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/affordance/s4_1_category.yaml")
    args = ap.parse_args()
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; new runs get a new folder")
    run = work / "runs/rc365_category/s4_1_v1"
    extract = work / "runs/rc365_labels/extract_v1"
    model = cat.load_model(run / "model/mug_handle.npz")
    sources = data.mug_sources(work, extract, "pretrain", "mug")
    order = episode_order(extract, "pretrain", "mug")
    per_mug: dict[str, list] = {}
    for inst, ep, step in order:
        per_mug.setdefault(inst, []).append((ep, step))
    rng = np.random.default_rng(SEED)
    rows, surfaces = [], {}
    for s in sources:
        reach = align.handle_reach(align.instance_points(s.frame, s.surface.points))
        frame = align.AlignedFrame(
            s.frame.origin, s.frame.rotation, s.frame.scale, align.length_warp(reach, model.handle_reference)
        )
        cat_pts = frame.point_to_category(s.surface.points)
        handle = align.handle_mask(cat_pts) & (np.abs(cat_pts[:, 1]) < HANDLE_ZONE_Y)
        z_lo, z_hi = float(cat_pts[handle, 2].min()), float(cat_pts[handle, 2].max())
        metric = lambda p: (np.asarray(p) - s.frame.origin) @ s.frame.rotation.T  # noqa: E731  (upright, metres)
        eps = per_mug[s.name]
        assert len(eps) == len(s.grasps), (s.name, len(eps), len(s.grasps))
        keep = rng.choice(len(s.surface.points), min(SURFACE_POINTS, len(s.surface.points)), replace=False)
        surfaces[s.name] = metric(s.surface.points[keep]).astype("f4")
        tree = cKDTree(s.surface.points)
        for g, (ep, step) in zip(s.grasps, eps):
            _, k = tree.query(g.centre)
            contact = s.surface.points[k]
            label = run / f"labels/CoffeeSetupMug/episode_{ep:06d}/category_event.npz"
            width = float(np.load(label, allow_pickle=True)["hold_width"]) if label.exists() else None
            c_cat = frame.point_to_category(contact[None])[0]
            rows.append(
                {
                    "mug": s.name,
                    "episode": ep,
                    "step": step,
                    "hold_width_m": width,
                    "centre_m": metric(g.centre).tolist(),
                    "contact_m": metric(contact).tolist(),
                    "closing_m": (s.frame.rotation @ g.closing).tolist(),
                    "approach_m": (s.frame.rotation @ g.approach).tolist(),
                    "contact_cat": c_cat.tolist(),
                    "centre_cat": frame.point_to_category(g.centre[None])[0].tolist(),
                    "on_handle": bool(c_cat[0] > align.HANDLE_X0 and abs(c_cat[1]) < HANDLE_ZONE_Y),
                    "handle_z_range_cat": [z_lo, z_hi],
                    "body_radius_m": float(1 / s.frame.scale[0]),
                    "body_height_m": float(1 / s.frame.scale[2]),
                }
            )
    out.mkdir(parents=True)
    (out / "grasps.json").write_text(json.dumps({"template_grasps": model.field.grasps, "rows": rows}, indent=1))
    np.savez_compressed(out / "mugs.npz", **surfaces)
    print(f"{len(rows)} grasps of {len(sources)} mugs -> {out}")


if __name__ == "__main__":
    main()
