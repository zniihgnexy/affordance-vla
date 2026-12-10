"""S4-1 round 3: re-read the closing-vs-long-axis number of the saved S4-0 scenes (CPU, numpy only).

A handle without a long axis (first / second singular value of its points < `AXIS_RATIO_MIN`; CabinetHandle036 is a
knob) has no handle axis, so the angle is undefined there. The scenes of round 2 stored the angle without that check.
For each saved scene this adds `handle_axis_ratio` (from the stored surface points, `category_event.npz`: half of the
instance's points, base frame) and sets `closing_vs_handle_axis_deg` to `null` (with the reason) where the ratio is
below the limit; every other number is kept. The round-2 file is kept as `numbers_round2.json`. The cells' summary
file `s40_scenes/summary.json` is rebuilt from the scenes (the round-2 one is kept as `summary_round2.json`).

  source envs/server/project_env.sh; export PYTHONPATH=$PWD
  python scripts/affordance/s4_1_s40_axis_fix.py --config configs/affordance/s4_1_category.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category_geom as geom
from affordance_vla.config import load_config

DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
UP = np.array([0.0, 0.0, 1.0])  # the base frame: z is up (the mugs stand on the counter)


def handle_points(cell: str, surface: np.ndarray) -> np.ndarray:
    return surface[geom.mug_handle_points(surface, UP)] if cell.startswith("M") else surface


def fix_scene(cell: str, scene: Path) -> dict:
    numbers = json.loads((scene / "numbers.json").read_text())
    if "handle_axis_ratio" in numbers:
        return numbers
    event = np.load(scene / "category_event.npz")
    surface = event["surface_base"].astype(float)
    new = geom.axis_numbers(handle_points(cell, surface), event["closing"])
    (scene / "numbers_round2.json").write_text(json.dumps(numbers, indent=1, default=float))
    old_angle = numbers["closing_vs_handle_axis_deg"]
    numbers["handle_axis_ratio"] = new["handle_axis_ratio"]
    numbers["closing_vs_handle_axis_note"] = new["closing_vs_handle_axis_note"]
    if new["closing_vs_handle_axis_deg"] is None:
        numbers["closing_vs_handle_axis_deg"] = None
    (scene / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
    now = numbers["closing_vs_handle_axis_deg"]
    print(f"{cell}/{scene.name}: ratio {new['handle_axis_ratio']:.2f} angle round 2 {old_angle:.1f} -> {now}")
    return numbers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    cfg = load_config(repo / args.config, [])
    root = Path(os.environ.get("W", DEFAULT_WORK_DIR)) / cfg["out"] / "s40_scenes"
    rows: dict = {}
    for cell in sorted(p for p in root.iterdir() if p.is_dir()):
        for scene in sorted(cell.glob("scene_*")):
            if (scene / "numbers.json").exists():
                rows.setdefault(cell.name, {})[scene.name.split("_")[1]] = fix_scene(cell.name, scene)
    summary = root / "summary.json"
    if summary.exists() and not (root / "summary_round2.json").exists():
        (root / "summary_round2.json").write_text(summary.read_text())
    summary.write_text(json.dumps(rows, indent=1, default=float))
    print(f"{sum(len(v) for v in rows.values())} scenes in {len(rows)} cells")


if __name__ == "__main__":
    main()
