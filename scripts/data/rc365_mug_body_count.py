"""Count the mug grasps of AFFO-15-style extraction folders and say how many are at the handle or at the body
(AFFO-36: is there any mug-body grasp to give the object family a second mug group?). CPU only, reads the
extraction folders only.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/data/rc365_mug_body_count.py runs/rc365_labels/extract_mug_v1 runs/rc365_labels/extract_v1
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np

from affordance_vla.plan import rc365_events as ev
from affordance_vla.plan import rc365_interaction_labels as lab
from affordance_vla.plan import rc365_symmetry as sym

DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def count(folder: Path) -> dict:
    results = ev.load_results(folder)
    grasps = [g for g in ev.object_grasps(results) if g.category == "mug"]
    surfaces = {g.instance: ev.load_surface(folder, g.instance) for g in grasps}
    items = {i.name: i for i in sym.build_items(grasps, surfaces)}
    kinds = collections.Counter()
    for g in grasps:
        handle = lab.is_handle_grasp(items[g.instance], np.asarray(g.grasp.centre))
        zone = "handle" if handle else "body"
        kinds[f"{g.split}:{zone}"] += 1
    return {
        "folder": str(folder),
        "episodes": len(results),
        "mug_grasps": len(grasps),
        "instances": len({g.instance for g in grasps}),
        "by_split_and_zone": dict(kinds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="+", help="extraction folders, relative to --work-dir")
    parser.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    args = parser.parse_args()
    for folder in args.folders:
        print(count(Path(args.work_dir) / folder))


if __name__ == "__main__":
    main()
