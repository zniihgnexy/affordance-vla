"""Can RoboCasa build a scene with a handle model we choose? (AFFO-45 §5 item 3; server, CPU only.)

Takes one OpenDrawer demonstration's ep_meta, replaces the cabinet style's handle by each model named on the command
line (a custom `style_id` dict, the route `KitchenArena` accepts), lets RoboCasa regenerate the scene (`env.reset()`,
no saved XML replayed) and reads the target drawer's handle back from the built model. Prints one JSON line per model.

  source envs/server/project_env.sh rc365
  "$RC365_PYTHON" scripts/rc365/ring_handle_control.py --episode 43 --models CabinetHandle004 CabinetHandle016
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import yaml

from affordance_vla.config import load_config
from affordance_vla.sim import ring_truth as rt
from affordance_vla.sim import robocasa365 as rc

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def style_with_handle(style_id, handle: str) -> dict:
    from robocasa.models.scenes.scene_registry import get_style_path

    with open(get_style_path(style_id=style_id)) as f:
        style = yaml.safe_load(f)
    cab = style["cabinet"]
    default = cab["default"] if isinstance(cab, dict) else cab
    default = [h for h in default if not str(h).startswith("CabinetHandle")] + [handle]
    style["cabinet"] = {"default": default}
    return style


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rc365_ring_drawer/sweep_v1.yaml")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, [])
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    ds = rc.dataset_dir(work / cfg["data_root"], cfg["task"], cfg["split"])
    env = rc.make_env(ds)
    episode = rc.load_episode(ds, args.episode, actions=False)
    base = copy.deepcopy(episode["ep_meta"])
    for handle in [None, *args.models]:
        meta = copy.deepcopy(base)
        if handle:
            meta["style_id"] = style_with_handle(base["style_id"], handle)
        (env.set_attrs_from_ep_meta if hasattr(env, "set_attrs_from_ep_meta") else env.set_ep_meta)(meta)
        try:
            env.reset()
            part = rt.read_part(env)
            shape = rt.handle_shape(part)
            out = {"asked": handle or "(as recorded)", "built": part.model_name, "drawer": part.drawer,
                   "handle_class": shape.reason if not shape.is_ring else "loop", "is_loop": bool(shape.is_ring),
                   "length_cm": round(shape.bar_length * 100, 1)}
        except Exception as exc:  # report, do not hide
            out = {"asked": handle or "(as recorded)", "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
