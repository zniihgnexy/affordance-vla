"""S1-1 v3: fit the per-kind / per-category templates of where to act, from the `pretrain` demos (no simulator).

Reads the extraction results (events of first touches of parts and lifted grasps of objects), keeps the `pretrain`
bundle only (the `target` kitchens and instances are never used to fit), writes
configs/affordance/instance_templates_v1.json
and prints the scatter of each template (median distance of the demonstrated contacts to the template's, in cm, and of
the closing lines and approach directions, in degrees).

  python scripts/affordance/fit_instance_templates.py --config configs/affordance/s1_1_labels_v3.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from affordance_vla.config import load_config
from affordance_vla.sim.rc365_afford_templates import fit_all

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="default: the config's `templates`")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    parts: dict[str, list] = defaultdict(list)
    for task, kind in cfg["parts"].items():
        for f in sorted((work / cfg["events"]["parts"]).glob(f"episodes/pretrain_{task}_*.json")):
            ev = json.loads(f.read_text())["events"]
            if ev and ev[0]["kind"] == "part" and ev[0].get("joint"):
                parts[kind].append(ev[0])
    objects: dict[str, list] = defaultdict(list)
    for f in sorted((work / cfg["events"]["objects"]).glob("episodes/pretrain_*.json")):
        for e in json.loads(f.read_text())["events"]:
            if e["kind"] == "object" and e["lift_m"] >= cfg["min_lift_m"]:
                objects[e["category"]].append(e)
                break
    source = {"events": cfg["events"], "split": "pretrain", "min_lift_m": cfg["min_lift_m"]}
    templates = fit_all(dict(parts), dict(objects), source)
    out = REPO / (args.out or cfg["templates"])
    out.write_text(json.dumps(templates, indent=1))
    for group in ("parts", "objects"):
        for name, t in templates[group].items():
            print(
                f"{group[:-1]:6s} {name:26s} n={t['n']:4d} contact scatter {t['p_spread_cm_median']:5.1f} cm  "
                f"closing {t['closing_spread_deg_median']:5.1f} deg approach {t['approach_spread_deg_median']:5.1f} deg"
            )
    print(f"{len(templates['parts'])} part kinds, {len(templates['objects'])} object categories -> {out}")


if __name__ == "__main__":
    main()
