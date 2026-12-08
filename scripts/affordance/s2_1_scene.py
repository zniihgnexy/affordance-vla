"""S2-1: one cached frame, one head -> the learned map, the decoded records (JSON) and the overlay (CPU, no simulator).

The overlay shows, per view, the head's score map (viridis), the decoded candidates in red with their confidence, the
demonstrated target in green and the template targets in yellow; grey hatching = cells without a label.
The records are `interaction_record/v1` (base frame, source "estimate", with the decode log); width, joint and travel
are not in a
head's map and not filled. `--out` gets `overlay.png`, `records.json`, `maps.npz`.

  python scripts/affordance/s2_1_scene.py --config configs/affordance/s2_1_heads.yaml \
      --sample pretrain_OpenDrawer_0001 \
      --frame far30 --head dense --seed 0 --out $W/runs/affordance_module/s2_1_heads_v1/scenes/OpenDrawer_0001_dense
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from s2_1_eval import CAMS, cameras_of, frame_targets_of

from affordance_vla.affordance.heads.data import GRID_PATCH
from affordance_vla.affordance.heads.predict import decode_head_frame
from affordance_vla.affordance.overlay import draw_candidate, draw_view
from affordance_vla.affordance.templates import record_from_candidates
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
YELLOW = (230, 200, 40)


def load_cache(root: Path) -> dict:
    c = root / "cache"
    return {
        "frames": json.loads((c / "frames.json").read_text()),
        "cams": dict(np.load(c / "cameras.npz")),
        "labels": {g: dict(np.load(c / f"labels_{g}.npz")) for g in ("dense", "grid")},
    }


def render_frame(cache: dict, preds: dict, head: str, i: int, title: str = ""):
    """(overlay image, candidates, maps, targets, frame entry) of frame `i`."""
    f, patch = cache["frames"][i], GRID_PATCH[head]
    cams = cameras_of(cache["cams"]["K"][i], cache["cams"]["T"][i])
    lab = cache["labels"]["dense" if head == "dense" else "grid"]
    depth_px = None
    if head == "regression":
        depth_px = [np.load(Path(f["dir"]) / f"view_{c}.npz")["depth"].astype(np.float32) for c in CAMS]
    out = {k: v[i] for k, v in preds.items()}
    cands, sel, maps = decode_head_frame(head, out, cams, patch, lab["depth"][i], depth_px)
    targets = frame_targets_of(Path(f["dir"]))
    panels = []
    for v, cam in enumerate(cams):
        rgb = cv2.cvtColor(cv2.imread(str(Path(f["dir"]) / f"rgb_{CAMS[v]}.png")), cv2.COLOR_BGR2RGB)
        # the map's cells without a label are drawn hatched (the module's heat layer reads `inst`)
        maps[v].inst = np.where(lab["valid"][i][v] if maps[v].patch == 14 else maps[v].inst, maps[v].inst, -1)
        demo = [
            {"point": g.point, "closing": g.closing, "approach": g.approach}
            for t in targets
            if t["source"] == "demo"
            for g in t["record"].grasps[:1]
        ]
        img = draw_view(
            rgb,
            maps[v],
            cam,
            [c for c in cands if any(q.view == v for q in c.peaks)] if head != "regression" else cands,
            demo,
            (title if v == 0 else " "),
        )
        for t in targets:
            if t["source"] != "demo":
                g = t["record"].grasps[0]
                draw_candidate(img[20:], cam, g.point, g.closing, g.approach, YELLOW)
        panels.append(img)
    return np.concatenate(panels, axis=1), cands, maps, targets, f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--frame", default="far30")
    ap.add_argument("--head", required=True, choices=["regression", "grid", "dense"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    root = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla")) / cfg["out"]
    cache = load_cache(root)
    i = next(k for k, f in enumerate(cache["frames"]) if f["sample"] == args.sample and f["frame"] == args.frame)
    preds = dict(np.load(root / "preds" / f"{args.head}_s{args.seed}.npz"))
    img, cands, maps, _, f = render_frame(
        cache, preds, args.head, i, f"{args.head} s{args.seed} {args.sample} {args.frame}"
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "overlay.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    tpl = json.loads((REPO / cfg["templates"]).read_text())
    records = record_from_candidates(cands, {}, {"sample": args.sample, "frame": args.frame, "head": args.head})
    (out / "records.json").write_text(json.dumps([r.to_dict() for r in records], indent=1, default=float))
    np.savez_compressed(
        out / "maps.npz",
        **{
            f"{k}_view{v}": getattr(m, k)
            for v, m in enumerate(maps)
            for k in ("score", "cdepth", "offset", "dir3d", "appr3d")
        },
    )
    print(len(cands), "candidates ->", out, "(templates not applied: kinds are not predicted)" if tpl else "")


if __name__ == "__main__":
    main()
