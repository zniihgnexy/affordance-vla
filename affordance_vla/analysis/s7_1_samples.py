"""The training samples of K-GT for M (mug) and D (drawer) with the geometry of their instance (AFFO-89, S7-1;
numpy, no simulator).

One sample = one episode of K-GT's category-level plan tables of the two platforms: the 102 human demonstrations per
task
(`kind == "demo"`), S4-1's counterfactual type (a) (same scene, another instance of the category: `cfa_*`) and type
(b) (same
handle, another grasp: `cf_*`). Everything is in the instance's own body frame (the mug body frame, the drawer part
frame),
where the label stores `body_point`, `body_closing`, `body_approach`; angles between them do not depend on the frame.

Where each thing comes from (S4-1 outputs, read only):
* labels of a demonstration: `<s4_1>/labels/<task>/episode_NNNNNN/category_event.npz`; of a counterfactual episode:
  bundle
  `<s4_1>/counterfactual/<bundle>/<task>/lerobot/category_labels/episode_NNNNNN.npz`, episode i = i-th of
  `sorted(samples/<task>/cf*)`;
* the instance of a demonstration: mug = the first lifted `mug` object event of the extraction record (the rule of
  `mug_sources`);
  drawer = the handle model in the episode's `model.xml.gz` (`handle_models`); of a type (a) sample:
  `record.json["instance"]`;
  of a type (b) sample: the instance of its source episode;
* the instance's surface points and face normals: the extraction's `surfaces/` (mug),
  `<s4_1>/model/drawer_surfaces/` (handle).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affordance_vla.plan.rc365_events import load_surface
from affordance_vla.sim.object_surface import Surface

MIN_LIFT_M = 0.03  # the rule of rc365_category_data.mug_sources


@dataclass(frozen=True)
class TrainSample:
    task: str
    kind: str  # "demo" | "a" | "b"
    name: str
    source_episode: int
    instance: str
    event_kind: str  # "grasp" (mug) | "slide" (drawer)
    contact: np.ndarray  # (3,) body frame
    closing: np.ndarray  # (3,) unit line, body frame
    approach: np.ndarray  # (3,) unit direction, body frame; zeros when the plan has no approach (slide)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(3)


def mug_instances(extract: Path, split: str = "pretrain") -> dict[int, str]:
    """Episode -> mug instance of the first lifted grasp (what `mug_sources` uses)."""
    out: dict[int, str] = {}
    for p in sorted((extract / "episodes").glob(f"{split}_CoffeeSetupMug_*.json")):
        r = json.loads(p.read_text())
        for e in r["events"]:
            if e["kind"] == "object" and e["category"] == "mug" and e["lift_m"] >= MIN_LIFT_M:
                out[r["episode"]] = e["instance"]
                break
    return out


def surface_of(task: str, instance: str, extract: Path, s4_1: Path) -> Surface:
    if task == "CoffeeSetupMug":
        return load_surface(extract, instance)
    with np.load(s4_1 / "model/drawer_surfaces" / f"{instance}.npz") as z:
        return Surface(z["points"], z["normals"])


def _row(label, task: str, kind: str, name: str, source: int, instance: str) -> TrainSample:
    return TrainSample(
        task, kind, name, source, instance, str(label["kind"]), np.asarray(label["body_point"], float),
        _unit(label["body_closing"]),
        _unit(label["body_approach"]) if np.linalg.norm(label["approach"]) > 1e-9 else np.zeros(3),
    )


def load_samples(s4_1: Path, extract: Path, task: str, demo_instance: dict[int, str], bundle: str = "lerobot_ab",
                 exclude: tuple[str, ...] = ()) -> list[TrainSample]:
    """All samples of one task. `demo_instance` maps a source episode to its instance (mug or drawer handle)."""
    rows: list[TrainSample] = []
    for folder in sorted((s4_1 / "labels" / task).glob("episode_*")):
        ep = int(folder.name.split("_")[1])
        if ep in demo_instance:
            with np.load(folder / "category_event.npz") as z:
                rows.append(_row(z, task, "demo", f"demo_{task}_{ep:04d}", ep, demo_instance[ep]))
    samples = s4_1 / "counterfactual/samples" / task
    names = sorted(p.name for p in samples.glob("cf*"))
    labels = s4_1 / "counterfactual" / bundle / task / "lerobot/category_labels"
    for i, name in enumerate(names):
        if name in exclude:
            continue
        record = json.loads((samples / name / "record.json").read_text())
        source = int(record["source_episode"])
        kind = "a" if name.startswith("cfa_") else "b"
        instance = record.get("instance") or demo_instance.get(source)
        if instance is None:
            continue
        with np.load(labels / f"episode_{i:06d}.npz") as z:
            rows.append(_row(z, task, kind, name, source, instance))
    return rows


def drawer_handles(s4_1: Path, work: Path, task: str = "OpenDrawer") -> dict[int, str]:
    """Pretrain episode -> handle model (from each episode's model.xml.gz, as `rc365_category_data.handle_models`)."""
    from affordance_vla.sim import rc365_category_data as data
    from affordance_vla.sim import robocasa365 as rc

    extract = work / "runs/rc365_labels/extract_v1"
    return data.handle_models(rc.dataset_dir(work / "data/robocasa365", task, "pretrain"), extract, "pretrain", task)
