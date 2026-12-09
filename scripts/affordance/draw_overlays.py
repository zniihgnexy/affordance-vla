"""Overlay pictures of the round trip: per part type and per object category, N samples, both views side by side.

Each picture: the true score map blended on the image, the decoded candidate (red: contact point, closing line,
approach arrow, confidence) and the true grasp (green). Samples come from rows.csv of roundtrip.py: those whose contact
is visible in both views first, evenly spaced. Pure numpy + OpenCV; runs anywhere.

  python scripts/affordance/draw_overlays.py --run $W/runs/affordance_module/s1_1_labels_v2 --per 2 [--variant pixel_3d]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from affordance_vla.affordance import io as aio
from affordance_vla.affordance import record as rec
from affordance_vla.affordance.evaluate import VARIANTS, decode_variant
from affordance_vla.affordance.overlay import draw_view
from affordance_vla.affordance.templates import load_templates

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right")


def pick(rows: list[dict], per: int) -> list[str]:
    """`per` sample names, evenly spaced, those visible in both views first."""
    both = [r["sample"] for r in rows if r["views_on_target"] == "2"]
    rest = [r["sample"] for r in rows if r["views_on_target"] == "1"]
    pool = both + rest
    idx = np.unique(np.linspace(0, max(len(both) - 1, 0), per).round().astype(int)) if both else []
    chosen = [both[i] for i in idx]
    return (chosen + [s for s in pool if s not in chosen])[:per]


def render(sample: Path, variant: str, templates: dict) -> np.ndarray:
    views = [aio.load_view(sample / f"view_{c}.npz") for c in CAMERAS]
    rgb = [cv2.imread(str(sample / f"rgb_{c}.png"))[..., ::-1] for c in CAMERAS]
    truth = rec.load(sample / "truth.json")
    cands, _ = decode_variant(views, VARIANTS[variant], templates)
    g = truth.grasps[0]
    tdict = [{"point": g.point, "closing": g.closing, "approach": g.approach}]
    name = f"{truth.part.role}  {sample.name}  vis {truth.meta['contact_visible']}"
    return np.concatenate(
        [
            draw_view(im, v, v.camera, cands, tdict, name if k == 0 else variant)
            for k, (v, im) in enumerate(zip(views, rgb))
        ],
        axis=1,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--variant", default="pixel_3d", choices=list(VARIANTS))
    ap.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="default: the four part kinds and the object categories with most samples",
    )
    ap.add_argument("--objects", type=int, default=12, help="how many object categories (most samples first)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    rt = run / "roundtrip_v1"
    out = Path(args.out) if args.out else run / "overlays"
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(rt / "rows.csv")) if r["variant"] == args.variant]
    templates = load_templates(rt / "templates.json")
    kinds = sorted({r["category"] for r in rows})
    parts = [k for k in kinds if not k.startswith("object:")]
    objs = sorted((k for k in kinds if k.startswith("object:")), key=lambda k: -sum(r["category"] == k for r in rows))
    chosen = args.categories or parts + objs[: args.objects]
    for kind in chosen:
        for k, name in enumerate(pick([r for r in rows if r["category"] == kind], args.per)):
            img = render(run / "samples" / name, args.variant, templates)
            path = out / f"{kind.replace(':', '_')}_{k}.png"
            cv2.imwrite(str(path), img[..., ::-1])
            print(path)


if __name__ == "__main__":
    main()
