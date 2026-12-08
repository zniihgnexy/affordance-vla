"""One scene: the dense map, the decoded record (JSON) and the overlay picture.

Either from a sample folder written by `gen_labels.py` (no simulator; runs anywhere), or straight from a demonstration
(`--task/--split/--episode`, needs the rc365 env: it replays the demo, labels it, then decodes). Writes to --out:
map_<camera>.png (score, direction, ids), overlay_<camera>.png (map + decoded candidate in red + truth in green),
record.json (decoded, base frame, with provenance and decode log), truth.json.
Settings: configs/affordance/s1_1_labels_v2.yaml; templates: --templates (from roundtrip.py, optional).

  S=$W/runs/affordance_module/s1_1_labels_v2
  python scripts/affordance/scene_demo.py --sample $S/samples/pretrain_OpenDrawer_0001 \\
      --templates $S/roundtrip_v1/templates.json --out $S/scene_demo/OpenDrawer_0001
  source envs/server/project_env.sh rc365
  "$RC365_PYTHON" scripts/affordance/scene_demo.py --task OpenDrawer --split pretrain --episode 1 --out $S/scene_demo/x
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2

from affordance_vla.affordance import io as aio
from affordance_vla.affordance import record as rec
from affordance_vla.affordance.evaluate import VARIANTS, decode_variant, variant_views
from affordance_vla.affordance.overlay import draw_view, heat_layer
from affordance_vla.affordance.templates import load_templates
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def from_sim(args, cfg):
    from affordance_vla.sim import robocasa365 as rc
    from affordance_vla.sim.rc365_afford_labels import build_sample

    ds = rc.dataset_dir(WORK / cfg["data_root"], args.task, args.split)
    env = rc.make_env(ds)
    episode = rc.load_episode(ds, args.episode, actions=False)
    rc.reset_to_episode(env, episode)
    events_dir = WORK / cfg["events"]["parts" if args.task in cfg["parts"] else "objects"]
    res = json.loads((events_dir / "episodes" / f"{args.split}_{args.task}_{args.episode:04d}.json").read_text())
    event = next(e for e in res["events"] if e["kind"] == "part" or e["lift_m"] >= cfg["min_lift_m"])
    s = build_sample(env, episode, event, args.task, cfg, {"episode": args.episode, "task": args.task})
    return s["views"], s["rgb"], s["record"]


def from_folder(d: Path):
    cams = [p.stem[5:] for p in sorted(d.glob("view_*.npz"))]
    views = [aio.load_view(d / f"view_{c}.npz") for c in cams]
    rgb = [cv2.imread(str(d / f"rgb_{c}.png"))[..., ::-1] for c in cams]
    return views, rgb, rec.load(d / "truth.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample")
    ap.add_argument("--task")
    ap.add_argument("--split", default="pretrain")
    ap.add_argument("--episode", type=int)
    ap.add_argument("--variant", default="pixel_3d", choices=list(VARIANTS))
    ap.add_argument("--templates", default=None)
    ap.add_argument("--config", default="configs/affordance/s1_1_labels_v2.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    views, rgb, truth = from_folder(Path(args.sample)) if args.sample else from_sim(args, cfg)
    templates = load_templates(args.templates) if args.templates else {}
    variant = VARIANTS[args.variant]
    cands, records = decode_variant(views, variant, templates, {"variant": args.variant})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    g = truth.grasps[0]
    true_dict = [{"point": g.point, "closing": g.closing, "approach": g.approach}]
    for v, im in zip(variant_views(views, VARIANTS["pixel"]), rgb):
        name = v.camera.name
        cv2.imwrite(str(out / f"map_{name}.png"), heat_layer(im, v)[..., ::-1])
        cv2.imwrite(
            str(out / f"overlay_{name}.png"),
            draw_view(im, v, v.camera, cands, true_dict, f"{truth.part.role} | {args.variant}")[..., ::-1],
        )
    for k, r in enumerate(records):
        rec.save(r, out / ("record.json" if k == 0 else f"record_{k}.json"))
    rec.save(truth, out / "truth.json")
    print(f"{len(cands)} candidates; confidence {[round(c.confidence, 2) for c in cands]}; written to {out}")


if __name__ == "__main__":
    main()
