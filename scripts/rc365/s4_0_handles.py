"""Which cabinet-handle models the OpenDrawer demonstrations show, and which registered ones they never show (AFFO-62).

A demonstration's kitchen style names one CabinetHandle model for every cabinet. This reads the `style_id` of every
`ep_meta.json` of the pretrain (and target) OpenDrawer bundle, maps it to the style file's handle and writes
<out>/handle_stats.json: counts per model in the pretrain demos, the models of the target bundle, the registered models,
and the held-out ones (registered, never in a pretrain demo). No simulator needed, only the RoboCasa checkout's files.

  python scripts/rc365/s4_0_handles.py --out $W/runs/rc365_category/s4_0_v1/conditions
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.s4_0_handles import handle_stats  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="OpenDrawer")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    robocasa = Path(os.environ.get("ROBOCASA_DIR", W / "repos/robocasa365")) / "robocasa"
    stats = handle_stats(W / "data/robocasa365/v1.0", args.task, robocasa)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "handle_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: (v if not isinstance(v, (dict, list)) else len(v)) for k, v in stats.items()}, indent=1))
    print("pretrain demo handles:", dict(Counter(stats["pretrain_demo_handles"]).most_common()))
    print("held out:", stats["heldout"])


if __name__ == "__main__":
    main()
