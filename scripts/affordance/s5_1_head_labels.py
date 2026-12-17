"""K-Pred's map head, step 0 (CPU, seconds): the label root the head trains on (AFFO-66, S5-1).

The S3-2 head was trained on S2-1's label frames (`<labels>/samples/<name>/{far30,far15,lead30}/`, per-demonstration labels). K-Pred's
head uses the category-level labels of S4-1 for M (`CoffeeSetupMug`) and D (`OpenDrawer`) and S2-1's frames for every other task, as
the issue says. This writes `<out>/samples/` as a tree of symbolic links (no frame is copied or changed):
  * every S2-1 sample whose task is not M or D  ->  the S2-1 folder;
  * every S4-1 frame folder `labels/<task>/episode_N/{far,lead30}`  ->  `samples/<sample>/{far30,lead30}`, a folder of links whose
    `targets.json` / `truth.json` also carry the demonstration's `layout_id` and `style_id` (S4-1's `far` is the frame
    rule S2-1 calls `far30`; there is no `far15` for S4-1);
and `<out>/composition.json` (frames per task and source).  Existing links are kept.
  python scripts/affordance/s5_1_head_labels.py --out $W/runs/rc365_category/s5_1_v1/head/labels
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

REPLACED = ("CoffeeSetupMug", "OpenDrawer")
S4_1_FRAMES = {"far": "far30", "lead30": "lead30"}


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_symlink() and not dst.exists():
        dst.symlink_to(src)


def link_with_kitchen(src: Path, dst: Path, kitchen: dict) -> None:
    """A frame folder of links to `src`'s files, except `targets.json` and `truth.json`, which are copies that also carry the demonstration's
    kitchen (`layout_id`, `style_id`): S4-1's frames do not record it, and the cache builder tags every frame's split by it."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in ("targets.json", "truth.json"):
            link(f, dst / f.name)
    targets = json.loads((src / "targets.json").read_text())
    targets["frame"] = {**targets["frame"], **kitchen}
    (dst / "targets.json").write_text(json.dumps(targets))
    truth = json.loads((src / "truth.json").read_text())
    truth["meta"] = {**truth["meta"], **kitchen}
    (dst / "truth.json").write_text(json.dumps(truth))


def kitchen_of(data_root: Path, task: str, episode: int, split: str = "pretrain") -> dict:
    from affordance_vla.sim.rc365_afford_sampling import _meta

    meta = _meta(data_root, split, task, episode)
    return {"layout_id": int(meta["layout_id"]), "style_id": int(meta["style_id"])}


def build(s2_1: Path, s4_1: Path, out: Path, data_root: Path) -> dict:
    count: Counter = Counter()
    for sample in sorted((s2_1 / "samples").iterdir()):
        task = sample.name.split("_")[1]
        if task not in REPLACED:
            link(sample, out / "samples" / sample.name)
            count[f"{task}:s2_1"] += len(list(sample.glob("*/targets.json")))
    for task in REPLACED:
        for episode in sorted((s4_1 / "labels" / task).glob("episode_*")):
            name = f"pretrain_{task}_{int(episode.name.split('_')[1]):04d}"
            for source, target in S4_1_FRAMES.items():
                if (episode / source / "targets.json").exists():
                    kitchen = kitchen_of(data_root, task, int(episode.name.split("_")[1]))
                    link_with_kitchen(episode / source, out / "samples" / name / target, kitchen)
                    count[f"{task}:s4_1"] += 1
    return dict(sorted(count.items()))


def main() -> None:
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2-1", type=Path, default=work / "runs/affordance_module/s2_1_labels_v1")
    ap.add_argument("--s4-1", type=Path, default=work / "runs/rc365_category/s4_1_v1")
    ap.add_argument("--data-root", type=Path, default=work / "data/robocasa365")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    composition = build(args.s2_1, args.s4_1, args.out, args.data_root)
    (args.out / "composition.json").write_text(json.dumps(composition, indent=1))
    print(json.dumps(composition, indent=1))


if __name__ == "__main__":
    main()
