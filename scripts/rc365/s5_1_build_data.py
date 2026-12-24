"""K-GT training data of S5-1 (AFFO-66; CPU only): plan tables from S4-1's category labels, the counterfactual bundles
without the excluded sample, the stage-5 data root, and the checks the issue asks for.

Stages (all read S4-1's outputs, which are never changed; nothing is deleted or overwritten, a finished target is skipped):
  tables   category-level plan tables: `<out>/plans_kgt/<task>` (human demonstrations of M and D; the other tasks link to
           AFFO-20's `plans_v2`), `<out>/plans_cf/<task>` (counterfactual episodes). Row format: `build_plan_table.py`.
  bundles  `<out>/data_root/{v1.0, category_cf/<task>/lerobot}`: links to S4-1's data, with its own `meta/` that lacks the
           excluded episodes (a symlink tree; the loader rebuilds its caches in the new `meta/`).
  check    `<out>/composition.json` and a printed table: episodes and frames per task and source, sampling shares of the
           mixture, the excluded samples are absent, which test scenes of the M_tall_thin cell appear in training.

  source envs/server/project_env.sh; export PYTHONPATH=$PWD
  python scripts/rc365/s5_1_build_data.py --config configs/rc365/s5_1/data.yaml --stage tables bundles check
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.config import load_config
from affordance_vla.training.category_plan_table import write_row

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
META_COPY = ("embodiment.json", "modality.json", "tasks.jsonl")  # caches (stats, step index) are rebuilt by the loader


def cf_names(s41: Path, task: str) -> list[str]:
    """Sample names in bundle order: S4-1 wrote episode i = the i-th of `sorted(samples/<task>/cf*)`."""
    return sorted(p.name for p in (s41 / "counterfactual/samples" / task).glob("cf*"))


def excluded_index(s41: Path, task: str, exclude: list[str]) -> dict[str, int]:
    names = cf_names(s41, task)
    return {n: names.index(n) for n in exclude if n in names}


def build_tables(cfg: dict) -> dict:
    s41, out = W / cfg["s4_1"], W / cfg["out"]
    report: dict = {}
    for task in cfg["tasks"]:
        demos = sorted((s41 / "labels" / task).glob("episode_*/category_event.npz"))
        for path in demos:
            ep = int(path.parent.name.split("_")[1])
            target = out / "plans_kgt" / task / f"episode_{ep:06d}.npz"
            if not target.exists():
                write_row(path, target)
        skip = set(excluded_index(s41, task, cfg["exclude"]).values())
        bundle = s41 / "counterfactual" / cfg["bundle"] / task / "lerobot/category_labels"
        cf = [p for p in sorted(bundle.glob("episode_*.npz")) if int(p.stem.split("_")[1]) not in skip]
        for path in cf:
            target = out / "plans_cf" / task / path.name
            if not target.exists():
                write_row(path, target)
        report[task] = {"demos": len(demos), "cf": len(cf), "cf_excluded": sorted(skip)}
    for src in sorted((W / cfg["plans_v2"]).iterdir()):
        link = out / "plans_kgt" / src.name
        link.parent.mkdir(parents=True, exist_ok=True)  # S7-2: a run without human demonstrations has no plans_kgt yet
        if src.is_dir() and not link.exists():
            link.symlink_to(src.resolve())
    return report


def build_bundles(cfg: dict) -> dict:
    s41, out = W / cfg["s4_1"], W / cfg["out"]
    root = out / "data_root"
    (root / "category_cf").mkdir(parents=True, exist_ok=True)
    link = root / "v1.0"
    if not link.exists():
        link.symlink_to((W / cfg["data_root"] / "v1.0").resolve())
    report = {}
    for task in cfg["tasks"]:
        src = s41 / "counterfactual" / cfg["bundle"] / task / "lerobot"
        dst = root / "category_cf" / task / "lerobot"
        (dst / "meta").mkdir(parents=True, exist_ok=True)
        for part in ("data", "videos", "extras", "category_labels"):
            if not (dst / part).exists():
                (dst / part).symlink_to(src / part)
        skip = set(excluded_index(s41, task, cfg["exclude"]).values())
        rows = [json.loads(x) for x in (src / "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
        kept = [r for r in rows if r["episode_index"] not in skip]
        (dst / "meta/episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
        info = json.loads((src / "meta/info.json").read_text())
        frames = sum(r["length"] for r in kept)
        info |= {"total_episodes": len(kept), "total_frames": frames, "total_videos": 3 * len(kept),
                 "splits": {"train": f"0:{len(rows)}"}}  # indices keep their gaps: the loader reads episodes.jsonl
        (dst / "meta/info.json").write_text(json.dumps(info, indent=2))
        for name in META_COPY:
            (dst / "meta" / name).write_text((src / "meta" / name).read_text())
        report[task] = {"episodes": len(kept), "frames": frames, "removed": sorted(skip)}
    return report


def _registry(path: Path):
    spec = importlib.util.spec_from_file_location("s5_1_registry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _meta_key(path: Path) -> tuple:
    meta = json.loads(path.read_text())
    obj = next(o for o in meta["object_cfgs"] if o["name"] == "obj")
    instance = Path(obj["info"]["mjcf_path"]).parent.name
    scaled = any("scale" in k for k in obj)
    return (meta["layout_id"], meta["style_id"], instance), scaled


def contact_gap_cm(folder: Path) -> dict:
    """Distance (cm) between the plan's contact and the gripper at the event step, over the rows of a plan table folder:
    a frame error (the first K-GT tables had 70 cm) shows here at once."""
    gaps = []
    for path in sorted(folder.glob("episode_*.npz")):
        with np.load(path) as row:
            gaps.append(100 * float(np.linalg.norm(row["contact"] - row["rel"][int(row["event_step"])])))
    if not gaps:
        return {"rows": 0}
    q = np.percentile(gaps, [50, 90, 100])
    return {"rows": len(gaps), "median": round(float(q[0]), 1), "p90": round(float(q[1]), 1), "max": round(float(q[2]), 1)}


def check(cfg: dict) -> dict:
    s41, out = W / cfg["s4_1"], W / cfg["out"]
    mix = _registry(REPO / cfg["registry"]).DATASET_NAMED_MIXTURES[cfg["mixture"]]
    total_w = sum(w for _, w, _ in mix)
    rows, train_scenes, scaled = [], set(), 0
    for name, weight, _ in mix:
        root = W / cfg["data_root"] if name.startswith("v1.0") else out / "data_root"
        info = json.loads((root / name / "meta/info.json").read_text())
        label = name.split("/")[3] if name.startswith("v1.0") else name.split("/")[1]
        kind = "mg" if "/mg/" in name else "cf" if name.startswith("category_cf") else "human"
        rows.append({"task": label, "source": kind, "episodes": info["total_episodes"], "frames": info["total_frames"],
                     "weight": weight, "share": weight / total_w})
        if label in cfg["tasks"] and kind in ("human", "cf"):
            for meta in sorted((root / name / "extras").glob("episode_*/ep_meta.json")):
                key, has_scale = _meta_key(meta) if label == "CoffeeSetupMug" else (None, False)
                scaled += has_scale
                if key:
                    train_scenes.add(key)
    excluded = {t: sorted(excluded_index(s41, t, cfg["exclude"]).values()) for t in cfg["tasks"]}
    for t, idx in excluded.items():
        kept = [json.loads(x)["episode_index"] for x in
                (out / "data_root/category_cf" / t / "lerobot/meta/episodes.jsonl").read_text().splitlines()]
        tables = {int(p.stem.split("_")[1]) for p in (out / "plans_cf" / t).glob("episode_*.npz")}
        assert not set(idx) & set(kept) and not set(idx) & tables, f"excluded {t} {idx} still in training"
    test = [json.loads(x) for x in (W / cfg["s4_0_eval"]).read_text().splitlines()]
    test = [r for r in test if r["condition"] == "M_tall_thin"]
    test_scenes = [(r["layout_id"], r["style_id"], r["built"]["instance"].split("/")[-1]) for r in test]
    shared = [s for s in test_scenes if s in train_scenes]
    gaps = {f"{table}/{t}": contact_gap_cm(out / table / t)
            for table in ("plans_kgt", "plans_cf") for t in cfg["tasks"]}
    gaps |= {f"plans_v2/{t}": contact_gap_cm(W / cfg["plans_v2"] / t) for t in cfg["tasks"]}  # AFFO-20's, the reference
    result = {"rows": rows, "contact_to_gripper_at_event_cm": gaps, "excluded_episode_index": excluded, "mug_episodes_with_object_scale": scaled,
              "tall_thin": {"episodes": len(test), "scale": test[0]["built"]["object_scale"],
                            "layout_style_instance_in_training": len(shared),
                            "training_layout_style_instance_triples": len(train_scenes)}}
    (out / "composition.json").write_text(json.dumps(result, indent=1))
    for r in rows:
        print(f"{r['task']:28s} {r['source']:6s} eps={r['episodes']:5d} frames={r['frames']:8d} share={r['share']:.3f}")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")  # S7-2: a trial folder instead of the config's
    ap.add_argument("--stage", nargs="+", choices=["tables", "bundles", "check"], required=True)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    for stage in args.stage:
        result = {"tables": build_tables, "bundles": build_bundles, "check": check}[stage](cfg)
        if stage != "check":
            print(stage, json.dumps(result, indent=1))
    np.set_printoptions(precision=3)


if __name__ == "__main__":
    main()
