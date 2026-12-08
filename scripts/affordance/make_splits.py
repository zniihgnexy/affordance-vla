"""Fill configs/affordance/splits_v1.yaml from the generated samples: unseen kitchens and held-out part models.

Rule for kitchens: layouts that occur only in `target` bundle samples. Rule for part models: every fourth model name in
sorted order (deterministic), among the models of the part tasks. CPU only, reads the samples' truth.json.

  python scripts/affordance/make_splits.py --run $W/runs/affordance_module/s1_1_labels_v2 [--write]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", default="configs/affordance/splits_v1.yaml")
    ap.add_argument("--write", action="store_true", help="write the lists into the splits file (else print them)")
    args = ap.parse_args()
    metas = [json.loads(p.read_text()) for p in sorted((Path(args.run) / "samples").glob("*/truth.json"))]
    seen_layouts = {m["meta"]["layout_id"] for m in metas if m["meta"]["bundle_split"] == "pretrain"}
    target_layouts = {m["meta"]["layout_id"] for m in metas if m["meta"]["bundle_split"] == "target"}
    unseen = sorted(target_layouts - seen_layouts)
    models = sorted(
        {m["part"]["model"] or m["part"]["id"] for m in metas if not m["part"]["role"].startswith("object:")}
    )
    heldout = models[::4]
    print(
        f"{len(metas)} samples; layouts: {len(seen_layouts)} in pretrain, {len(target_layouts)} in target, "
        f"{len(unseen)} unseen"
    )
    print(f"{len(models)} part models, {len(heldout)} held out")
    if args.write:
        path = REPO / args.splits
        cfg = yaml.safe_load(path.read_text())
        cfg["unseen_layouts"], cfg["heldout_part_models"] = unseen, heldout
        text = path.read_text().splitlines()
        out = []
        for line in text:
            if line.startswith("unseen_layouts:"):
                line = f"unseen_layouts: {json.dumps(unseen)}"
            elif line.startswith("heldout_part_models:"):
                line = f"heldout_part_models: {json.dumps(heldout)}"
            out.append(line)
        path.write_text("\n".join(out) + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
