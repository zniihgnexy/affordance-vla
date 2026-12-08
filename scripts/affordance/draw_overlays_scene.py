"""v3 overlay pictures: every labelled instance of a frame, both views side by side, one picture per (sample, frame).

Score map blended on the image; true targets in green (source demo: the demonstrated one) or yellow (source template:
placed by the kind's template); decoded candidates in red with their confidence. Samples: per part kind and per
object categories, those whose demonstrated contact is seen in both views first, evenly spaced. numpy + OpenCV only.

  python scripts/affordance/draw_overlays_scene.py --run $W/runs/affordance_module/s1_1_labels_v3 --per 2 \
      --variant pixel_3d_cd --frames far lead30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from affordance_vla.affordance import io as aio
from affordance_vla.affordance import record as rec
from affordance_vla.affordance.evaluate import ALL_VARIANTS, decode_variant
from affordance_vla.affordance.overlay import PRED, TRUTH, draw_candidate, heat_layer
from affordance_vla.affordance.templates import load_templates

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right")
TEMPLATE = (255, 200, 0)  # RGB: a true target placed by a template
ZOOM = 2  # the views are 256 px: enlarged for reading


def strip(width: int, text: str) -> np.ndarray:
    bar = np.full((20, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
    return bar


def render(frame_dir: Path, variant: str, templates: dict) -> np.ndarray:
    views = [aio.load_view(frame_dir / f"view_{c}.npz") for c in CAMERAS]
    rgb = [cv2.imread(str(frame_dir / f"rgb_{c}.png"))[..., ::-1] for c in CAMERAS]
    data = json.loads((frame_dir / "targets.json").read_text())
    cands, _ = decode_variant(views, ALL_VARIANTS[variant], templates)
    info = data["frame"]
    title = f"{frame_dir.parent.name} {frame_dir.name} step {info['frame_step']} gripper {info['gripper_dist_m']:.2f} m"
    panels = []
    for vm, im in zip(views, rgb):
        img = heat_layer(im, vm)
        for t in data["targets"]:
            g = rec.Record.from_dict(t["record"]).grasps[0]
            colour = TRUTH if t["source"] == "demo" else TEMPLATE
            draw_candidate(img, vm.camera, g.point, g.closing, g.approach, colour)
        for c in cands:
            draw_candidate(img, vm.camera, c.point, c.closing, c.approach, PRED, f"{c.confidence:.2f}")
        panels.append(img)
    both = cv2.resize(np.concatenate(panels, axis=1), None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
    label = (
        f"{title} | {len(data['targets'])} true (green demo, yellow template), {len(cands)} decoded (red) | {variant}"
    )
    return np.concatenate([strip(both.shape[1], label), both])


def catalogue(run: Path, frame: str) -> list[dict]:
    """Per sample: the demonstrated target's kind, how many views see its contact, how many targets the frame has."""
    rows = []
    for f in sorted((run / "samples").glob(f"*/{frame}/targets.json")):
        d = json.loads(f.read_text())
        demo = next(t for t in d["targets"] if t["source"] == "demo")
        rows.append(
            {
                "dir": f.parent,
                "kind": demo["kind"],
                "views": sum(demo["contact_visible"]),
                "n": len(d["targets"]),
            }
        )
    return rows


def pick(rows: list[dict], per: int) -> list[dict]:
    """`per` samples, evenly spaced: contact in both views and several targets first."""
    ranked = sorted(rows, key=lambda r: (-r["views"], -min(r["n"], 6)))
    pool = [r for r in ranked if r["views"] == ranked[0]["views"] and r["n"] >= min(3, ranked[0]["n"])] or ranked
    idx = np.unique(np.linspace(0, len(pool) - 1, per).round().astype(int))
    return [pool[i] for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--variant", default="pixel_3d_cd", choices=list(ALL_VARIANTS))
    ap.add_argument("--frames", nargs="+", default=["far", "lead30"])
    ap.add_argument("--objects", type=int, default=6, help="how many object categories (most samples first)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "overlays"
    out.mkdir(parents=True, exist_ok=True)
    templates = load_templates(run / "roundtrip" / "templates.json")
    for frame in args.frames:
        rows = catalogue(run, frame)
        kinds = sorted({r["kind"] for r in rows})
        parts = [k for k in kinds if not k.startswith("object:")]
        objs = sorted((k for k in kinds if k.startswith("object:")), key=lambda k: -sum(r["kind"] == k for r in rows))
        for kind in parts + objs[: args.objects]:
            for k, r in enumerate(pick([r for r in rows if r["kind"] == kind], args.per)):
                path = out / f"{frame}_{kind.replace(':', '_')}_{k}.png"
                cv2.imwrite(str(path), render(r["dir"], args.variant, templates)[..., ::-1])
                print(path)


if __name__ == "__main__":
    main()
