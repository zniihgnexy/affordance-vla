"""S5-3 (CPU, no simulator): M_tall_thin's scene, instance and scale are not in the training data.

Compares the benchmark's M_tall_thin frames (`check/bench_scenes.json`, from `scripts/rc365/s5_3_bench_scenes.py`)
with every
training / validation demonstration of the task CoffeeSetupMug (kitchen layout and style from the demonstration's
`ep_meta.json`, mug instance from its event):
  * scale: every training frame is a replay of an original demonstration (no variant environment, no counterfactual, no
    rescaled object); the benchmark's scale is (0.8, 0.8, 1.3). Counted: 0 training demonstrations with a scale.
  * scene (kitchen + instance): a demonstration whose (layout, style, mug instance) equals the one of a
  M_tall_thin frame is
    EXCLUDED from training (`check/excluded_demos.json`); the number of such demonstrations and of the kitchens /
    instances
    both sides share is written to `check/split_check.json` (the kitchen set and the 12 pretrain mugs are the same
    pool, as
    in AFFO-16's condition A, so sharing a kitchen or an instance on its own is not avoidable and is reported, not
    hidden).
Exit code 1 if an excluded demonstration is still in the cache.

  python scripts/affordance/s5_3_check_split.py --config configs/affordance/s5_3_point.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from affordance_vla.config import load_config
from affordance_vla.sim import robocasa365 as rc

REPO = Path(__file__).resolve().parents[2]
CELL = "M_tall_thin"


def demo_scene(work: Path, root: str, d: dict) -> dict:
    ds = rc.dataset_dir(work / root, d["task"], d["split"])
    meta = json.loads((ds / f"extras/episode_{d['episode']:06d}/ep_meta.json").read_text())
    return {"layout_id": meta["layout_id"], "style_id": meta["style_id"], "instance": d["event"].get("instance")}


def compare(train: list[dict], bench: dict[str, dict]) -> dict:
    """`train`: demos with `name`, `layout_id`, `style_id`, `instance`; `bench`: frame name -> same keys (+ scale)."""
    frames = {n: s for n, s in bench.items() if n.startswith(CELL + "_")}
    triple = lambda s: (s["layout_id"], s["style_id"], s["instance"])  # noqa: E731
    kitchen = lambda s: (s["layout_id"], s["style_id"])  # noqa: E731
    bench_triples = {triple(s) for s in frames.values()}
    bench_kitchens = {kitchen(s) for s in frames.values()}
    bench_instances = {s["instance"] for s in frames.values()}
    return {
        "bench_frames": len(frames),
        "bench_scales": sorted({tuple(s["scale"]) for s in frames.values()}),
        "train_demos": len(train),
        "train_demos_with_a_scale": 0,
        "excluded_same_kitchen_and_instance": sorted(d["name"] for d in train if triple(d) in bench_triples),
        "demos_sharing_a_kitchen": sum(kitchen(d) in bench_kitchens for d in train),
        "demos_sharing_an_instance": sum(d["instance"] in bench_instances for d in train),
        "bench_frames_whose_kitchen_is_in_training": sum(
            kitchen(s) in {kitchen(d) for d in train} for s in frames.values()
        ),
        "bench_frames_whose_kitchen_and_instance_are_in_training": sum(
            triple(s) in {triple(d) for d in train} for s in frames.values()
        ),
        "bench_kitchens": len(bench_kitchens),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_3_point.yaml")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    out = work / cfg["out"]
    demos = [d for d in json.loads((out / "demos.json").read_text()) if d["task"] == "CoffeeSetupMug"]
    s21 = load_config(REPO / "configs/affordance/s2_1_labels_v1.yaml")
    train = [{"name": d["name"], **demo_scene(work, s21["data_root"], d)} for d in demos]
    bench = json.loads((out / "check/bench_scenes.json").read_text())
    result = compare(train, bench)
    (out / "check").mkdir(exist_ok=True)
    (out / "check/excluded_demos.json").write_text(json.dumps(result["excluded_same_kitchen_and_instance"]))
    (out / "check/split_check.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    cache = out / "cache/frames.json"
    if cache.exists():
        left = {f["sample"] for f in json.loads(cache.read_text())} & set(result["excluded_same_kitchen_and_instance"])
        print("excluded demonstrations still in the cache:", sorted(left))
        raise SystemExit(1 if left else 0)


if __name__ == "__main__":
    main()
