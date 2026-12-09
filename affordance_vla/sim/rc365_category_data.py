"""RoboCasa365 adapter of the category-level labels (AFFO-63, S4-1): source instances from the extraction records, and
the geometry of an instance in a live environment.

Sources (`category_map.CategorySource`) come from the extraction runs of AFFO-15 / AFFO-18 (`rc365_events`
semantics) and
the lerobot states of the same episodes: the grasp or touch in the instance's body frame, and the direction the gripper
travelled over the `APPROACH_STEPS` steps before it (read from `observation.state`, as the plan of AFFO-20 does).

- mug (`mug_sources`): the first lifted grasp of every (episode, object) of the category; frame = the category frame
  of AFFO-15 fitted to the instance's surface; the surface file of the extraction;
- drawer handle (`drawer_sources`): the part touch of every OpenDrawer episode; frame = the part body's frame (origin
  at the body origin); the handle's surface comes from the scene (`part_surface`, cached per handle model).

Only the part that reads a live environment needs the robocasa365 env; the rest is numpy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from affordance_vla.affordance.category import InstanceGeometry, identity_frame
from affordance_vla.affordance.category_map import CategoryGrasp, CategorySource
from affordance_vla.plan.category_frame import fit_frame
from affordance_vla.plan.rc365_events import load_surface, mean_up
from affordance_vla.sim.object_surface import Surface, body_meshes, sample_faces

APPROACH_STEPS = 10
MIN_APPROACH_M = 0.005
MIN_LIFT_M = 0.03
SLIDE = 2
PART_SURFACE_POINTS = 3000
BASE_BODY = "mobilebase0_base"


def _mat(v) -> np.ndarray:
    return np.asarray(v, float).reshape(3, 3)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros(3)


def quat_to_mat(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def read_state(work: Path, task: str, split: str, episode: int) -> np.ndarray:
    """(T, 16) `observation.state` of a human episode: base pos 0:3, base quat xyzw 3:7, gripper in base 7:10."""
    from affordance_vla.sim import robocasa365 as rc

    ds = rc.dataset_dir(work / "data/robocasa365", task, split)
    path = ds / f"data/chunk-000/episode_{episode:06d}.parquet"
    return np.stack(pd.read_parquet(path, columns=["observation.state"])["observation.state"].values)


def world_path_before(state: np.ndarray, step: int) -> np.ndarray:
    """Unit world direction of the gripper's travel over the APPROACH_STEPS before `step` (zeros if < 5 mm)."""
    world = np.stack(
        [state[t, 0:3] + quat_to_mat(state[t, 3:7]) @ state[t, 7:10] for t in (max(0, step - APPROACH_STEPS), step)]
    )
    d = world[1] - world[0]
    return _unit(d) if np.linalg.norm(d) >= MIN_APPROACH_M else np.zeros(3)


def mug_sources(work: Path, extract: Path, split: str, category: str = "mug") -> list[CategorySource]:
    """One source per mug instance of `split` in the extraction run `extract`, from its lifted grasps."""
    found: dict[str, list] = {}
    for p in sorted((extract / "episodes").glob(f"{split}_*.json")):
        r = json.loads(p.read_text())
        state, seen = None, set()
        for e in r["events"]:
            if e["kind"] != "object" or e["category"] != category or e["lift_m"] < MIN_LIFT_M or e["object"] in seen:
                continue
            seen.add(e["object"])
            state = read_state(work, r["task"], split, r["episode"]) if state is None else state
            rot, ee = _mat(e["obj_rot"]), _mat(e["ee_rot"])
            g = CategoryGrasp(
                rot.T @ (np.asarray(e["grasp_centre"]) - np.asarray(e["obj_pos"])),
                _unit(rot.T @ ee[:, 0]),
                _unit(rot.T @ ee[:, 2]),
                rot.T @ world_path_before(state, int(e["step"])),
            )
            base_in_obj = rot.T @ (np.asarray(e["base_pos"]) - np.asarray(e["obj_pos"]))
            found.setdefault(e["instance"], []).append((g, base_in_obj, _mat(e["rest_rot"]).T @ np.array([0, 0, 1.0])))
    out = []
    for name in sorted(found):
        rows = found[name]
        up, _ = mean_up([r[2] for r in rows])
        surface = load_surface(extract, name)
        out.append(
            CategorySource(
                name, surface, fit_frame(surface.points, up), tuple(r[0] for r in rows), tuple(r[1] for r in rows)
            )
        )
    return out


@dataclass(frozen=True)
class PartTouchRow:
    """A drawer-handle touch in the part body's frame (metres), with the handle model and the opening direction."""

    episode: int
    handle_model: str
    grasp: CategoryGrasp
    motion: np.ndarray  # unit, joint axis x open sign, part frame
    contact: np.ndarray  # mean finger contact point, part frame


def part_touch_rows(work: Path, extract: Path, split: str, task: str, models: dict[int, str]) -> list[PartTouchRow]:
    """One row per episode of `task`; `models` says which handle model each episode's part has (from the model xml)."""
    rows = []
    for p in sorted((extract / "episodes").glob(f"{split}_{task}_*.json")):
        r = json.loads(p.read_text())
        e = next((x for x in r["events"] if x["kind"] == "part"), None)
        if e is None or e.get("joint_type") != SLIDE or r["episode"] not in models:
            continue
        rot = _mat(e["part_rot"])
        change = e["q_end"] - e["q_start"]
        sign = float(np.sign(change)) if abs(change) > 1e-3 else 0.0
        if sign == 0.0:
            continue
        state = read_state(work, task, split, r["episode"])
        ee = _mat(e["ee_rot"])
        pts = np.array(e["points"]) if e["points"] else np.asarray(e["grasp_centre"])[None]
        g = CategoryGrasp(
            rot.T @ (np.asarray(e["grasp_centre"]) - np.asarray(e["part_pos"])),
            _unit(rot.T @ ee[:, 0]),
            _unit(rot.T @ ee[:, 2]),
            rot.T @ world_path_before(state, int(e["step"])),
        )
        rows.append(
            PartTouchRow(
                r["episode"],
                models[r["episode"]],
                g,
                _unit(sign * (rot.T @ np.asarray(e["joint_axis"]))),
                rot.T @ (pts.mean(0) - np.asarray(e["part_pos"])),
            )
        )
    return rows


def handle_models(ds: Path, extract: Path, split: str, task: str) -> dict[int, str]:
    """Episode -> visual handle model (`..._CabinetHandle049_vis` -> `CabinetHandle049`), from the episode's
    model.xml.gz."""
    import gzip
    import re
    import xml.etree.ElementTree as ET

    out = {}
    for p in sorted((extract / "episodes").glob(f"{split}_{task}_*.json")):
        r = json.loads(p.read_text())
        e = next((x for x in r["events"] if x["kind"] == "part"), None)
        if e is None:
            continue
        xml = gzip.open(ds / "extras" / f"episode_{r['episode']:06d}" / "model.xml.gz", "rb").read().decode()
        for b in ET.fromstring(xml).iter("body"):
            if b.get("name") == e["part"]:
                for g in b.iter("geom"):
                    m = re.search(r"(CabinetHandle\d+)", g.get("mesh") or "")
                    if m:
                        out[r["episode"]] = m.group(1)
                        break
    return out


def drawer_sources(rows: list[PartTouchRow], surfaces: dict[str, Surface]) -> list[CategorySource]:
    """One source per handle MODEL (the grasps of every episode that had it), frame = the part frame."""
    by: dict[str, list[PartTouchRow]] = {}
    for r in rows:
        if r.handle_model in surfaces:
            by.setdefault(r.handle_model, []).append(r)
    return [
        CategorySource(m, surfaces[m], identity_frame(), tuple(r.grasp for r in rs), ()) for m, rs in sorted(by.items())
    ]


# ---- live environment ------------------------------------------------------------------------------------------------


def _pose(env, body: int) -> tuple[np.ndarray, np.ndarray]:
    d = env.sim.data
    return d.xmat[body].reshape(3, 3).copy(), d.xpos[body].copy()


def base_pose(env) -> tuple[np.ndarray, np.ndarray]:
    return _pose(env, env.sim.model.body_name2id(BASE_BODY))


def subtree(model, root: int) -> list[int]:
    parent = model.body_parentid
    out = []
    for b in range(model.nbody):
        x = b
        while x != 0 and x != root:
            x = int(parent[x])
        if x == root:
            out.append(b)
    return out


def part_surface(env, body: int, count: int = PART_SURFACE_POINTS, seed: int = 0) -> Surface:
    """Visual surface (points and normals) of a part body and its sub-bodies, in the part body's frame, current
    state."""
    m = env.sim.model
    r_p, t_p = _pose(env, body)
    pts, nrm = [], []
    for b in subtree(m, body):
        try:
            verts, faces = body_meshes(m, b)
        except ValueError:
            continue
        r_b, t_b = _pose(env, b)
        verts_p = ((verts @ r_b.T + t_b) - t_p) @ r_p
        s = sample_faces(verts_p, faces, count, np.random.default_rng(seed + b))
        pts.append(s.points)
        nrm.append(s.normals)
    if not pts:
        raise ValueError("the part has no visual mesh")
    return Surface(np.concatenate(pts), np.concatenate(nrm))


def part_geometry(env, body: int, count: int = PART_SURFACE_POINTS) -> InstanceGeometry:
    """A part (handle) in the current state as an `InstanceGeometry` (surface in its body frame)."""
    m = env.sim.model
    rot, pos = _pose(env, body)
    rb, tb = base_pose(env)
    return InstanceGeometry(m.body_id2name(body), part_surface(env, body, count), rot, pos, rb, tb, None, "")


def object_geometry(env, name: str, count: int = 3000) -> InstanceGeometry:
    """A scene object (mug) in the current state: surface in its body frame, its pose, up at the current pose."""
    from affordance_vla.sim.rc365_scan import object_surface

    m = env.sim.model
    body = m.body_name2id(env.objects[name].root_body)
    rot, pos = _pose(env, body)
    rb, tb = base_pose(env)
    return InstanceGeometry(name, object_surface(env, name, count), rot, pos, rb, tb, rot.T @ np.array([0, 0, 1.0]), "")


def drawer_surfaces(
    work: Path, extract: Path, ds: Path, split: str, task: str, models: dict[int, str], cache: Path, count: int
) -> dict[str, Surface]:
    """One handle surface (part frame) per handle model, read from the first scene of `split` that has it; cached."""
    from affordance_vla.sim import robocasa365 as rc

    cache.mkdir(parents=True, exist_ok=True)
    first: dict[str, int] = {}
    for ep, mdl in sorted(models.items()):
        first.setdefault(mdl, ep)
    surfaces, env = {}, None
    for mdl, ep in first.items():
        f = cache / f"{mdl}.npz"
        if f.exists():
            z = np.load(f)
            surfaces[mdl] = Surface(z["points"], z["normals"])
            continue
        env = env or rc.make_env(ds)
        episode = rc.load_episode(ds, ep, actions=False)
        rc.reset_to_episode(env, episode)
        res = json.loads((extract / "episodes" / f"{split}_{task}_{ep:04d}.json").read_text())
        event = next(e for e in res["events"] if e["kind"] == "part")
        rc.set_state(env, episode["states"][event["step"]])
        s = part_surface(env, env.sim.model.body_name2id(event["part"]), count)
        np.savez_compressed(f, points=s.points, normals=s.normals)
        surfaces[mdl] = s
    return surfaces
