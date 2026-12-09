"""Handle models in demonstrations versus the registry (AFFO-62). Pure file reading, no simulator."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from affordance_vla.sim.rc365_variants import style_handle

HANDLE_KEY = re.compile(r'^\s+"(CabinetHandle\d+)":', re.M)


def style_file(robocasa: Path, style_id: int) -> Path:
    """The style yaml of an integer style id: styles 1-10 are the test styles, the rest train (RoboCasa's rule)."""
    folder = "test" if 1 <= style_id <= 10 else "train"
    return robocasa / f"models/assets/scenes/kitchen_styles/{folder}/style{style_id:03d}.yaml"


def demo_handles(bundle: Path, robocasa: Path) -> list[str]:
    """The handle model of each demonstration of a bundle's `lerobot` folder, in episode order."""
    out = []
    for meta in sorted(bundle.glob("extras/episode_*/ep_meta.json")):
        style_id = json.loads(meta.read_text())["style_id"]
        if isinstance(style_id, dict):
            handle = style_handle(style_id)
        else:
            handle = style_handle(yaml.safe_load(style_file(robocasa, int(style_id)).read_text()))
        out.append(handle or "none")
    return out


def registered_handles(robocasa: Path) -> list[str]:
    """The CabinetHandleNNN models the cabinet panel registry can build."""
    return sorted(set(HANDLE_KEY.findall((robocasa / "models/fixtures/cabinet_panels.py").read_text())))


def handle_stats(data_root: Path, task: str, robocasa: Path) -> dict[str, Any]:
    pretrain = sorted(data_root.glob(f"pretrain/*/{task}/*/lerobot"))[-1]
    target = sorted(data_root.glob(f"target/*/{task}/*/lerobot"))[-1]
    seen, target_handles = demo_handles(pretrain, robocasa), demo_handles(target, robocasa)
    registry = registered_handles(robocasa)
    return {
        "task": task,
        "pretrain_demos": len(seen),
        "pretrain_demo_handles": seen,
        "pretrain_counts": dict(Counter(seen).most_common()),
        "target_counts": dict(Counter(target_handles).most_common()),
        "registered": registry,
        "heldout": [h for h in registry if h not in set(seen)],
    }
