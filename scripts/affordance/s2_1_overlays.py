"""S2-1 step 7 (CPU): overlays of the learned maps and decoded records: 2 per head and per part / object type.

Frames: far30, unseen kitchen + instance (the main test set; the faucet has one instance, so its frames are from
unseen kitchen), seed 0; the first two samples (in name order) of each type that have a demonstrated target of that
type: no picking by result. Output: `<out>/overlays/<head>/<type>_<k>.png`.

  python scripts/affordance/s2_1_overlays.py --config configs/affordance/s2_1_heads.yaml
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from s2_1_scene import load_cache, render_frame

from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
TYPES = ("drawer_handle", "door_handle", "knob", "faucet_handle", "object")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    root = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla")) / cfg["out"]
    cache = load_cache(root)
    per = cfg["eval"]["overlays_per_group"]
    chosen = {}
    for t in TYPES:
        names = sorted(
            (f["sample"], i)
            for i, f in enumerate(cache["frames"])
            if f["frame"] == cfg["main_frame"]
            and f["split"] == ("unseen_kitchen" if t == "faucet_handle" else "unseen_both")
            and (f["kind"].startswith("object:") if t == "object" else f["kind"] == t)
        )
        chosen[t] = names[:per]
    for head in cfg["heads"]:
        preds = dict(np.load(root / "preds" / f"{head}_s{args.seed}.npz"))
        for t, items in chosen.items():
            for k, (name, i) in enumerate(items):
                img, *_ = render_frame(cache, preds, head, i, f"{head} s{args.seed} {name} {cfg['main_frame']}")
                path = root / "overlays" / head / f"{t}_{k}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(head, {t: len(v) for t, v in chosen.items()}, flush=True)


if __name__ == "__main__":
    main()
