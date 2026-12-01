"""Decide the action-type groups of the grasped objects (AFFO-36, `affordance_vla/plan/rc365_object_groups.py`) from
the extraction's events and surfaces, and write them with the numbers they rest on to <out>/groups.json. Reads only;
CPU only. Settings: configs/rc365_interaction/groups_*.yaml.

  /data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_object_groups.py \\
      --config configs/rc365_interaction/groups_category.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from affordance_vla.config import load_config, resolved
from affordance_vla.plan import rc365_events as ev
from affordance_vla.plan import rc365_interaction_io as io
from affordance_vla.plan import rc365_object_groups as og

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config if not Path(args.config).is_absolute() else args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    folders = [work / f for f in cfg["extract"]]
    events, seen = [], set()
    for f in folders:  # a grasp in two extractions counts once
        for e in io.select_events(ev.load_results(f), cfg["min_lift_m"]):
            if e["kind"] != "object":
                continue
            key = (e["split"], e["task"], e["episode"], e["object"])
            if key not in seen:
                seen.add(key)
                events.append(e)
    splits = ("pretrain", "target")
    out = {"counts": {s: dict(Counter(e["category"] for e in events if e["split"] == s)) for s in splits}}
    if cfg["rule"] == "category":
        out["groups"] = og.category_groups(events, cfg["min_events"])
    else:
        category_of = {e["instance"]: e["category"] for e in events}
        spreads = {}
        for folder in folders:
            for instance in category_of:
                path = folder / "surfaces" / f"{instance.replace('/', '__')}.npz"
                if instance not in spreads and path.exists():
                    spreads[instance] = og.spreads(ev.load_surface(folder, instance).points)
        shapes = og.category_shapes(spreads, category_of)
        out["shapes"] = shapes
        out["groups"] = og.shape_groups(shapes, cfg["elongated_below"], cfg["flat_below"], cfg["small_below"])
    members = Counter(out["groups"].values())
    out["group_events"] = {
        s: dict(Counter(out["groups"].get(e["category"], "mug") for e in events if e["split"] == s)) for s in splits
    }
    out["categories_per_group"] = dict(members)
    out["_source"] = resolved(cfg, args.config, args.set, REPO)
    target = work / cfg["out"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1))
    print(target, out["group_events"], flush=True)


if __name__ == "__main__":
    main()
