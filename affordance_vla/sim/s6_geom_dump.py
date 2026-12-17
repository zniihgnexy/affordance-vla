"""S6-1: dump the mug geometry of every benchmark frame, so the truth audit is numpy-only afterwards (AFFO-82).

Simulator side, CPU, needs the robocasa365 env. For every frame of the S5 offline benchmark (cell, index) the scene is reset
with the benchmark's seed (`episode_seed(base_seed, task, index)`, the seed `s5_bench_export.py` used) and written to
`<out>/geom/<cell>_<index>.npz`:

  surface_points, surface_normals   the 3000 points the category model sees (`rc365_scan.object_surface`, seed 0), body frame
  dense_points                      40000 points on the same visual mesh (seed 1), for distances to the handle at mm scale
  rot, pos, base_rot, base_pos, up  the pose of the mug body, of the robot base, and world up in the body frame
  truth_point_base                  the old truth contact (`rc365_category.category_truth_record`), recomputed here
  gt_contact_base_frame_file        the same number read from the benchmark frame file; the two must agree

Nothing here changes the benchmark: it only reads the frame files and the simulator.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from affordance_vla.sim import rc365_category as rcc
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim.object_surface import body_meshes, sample_faces
from affordance_vla.sim.rc365_policy_io import episode_seed
from affordance_vla.sim.rc365_variants import VariantEnv

DENSE_POINTS = 40000
DENSE_SEED = 1


def dense_mesh_points(env, name: str, count: int = DENSE_POINTS, seed: int = DENSE_SEED) -> np.ndarray:
    """Points on the visual mesh of the mug body (body frame), a finer sample than the model's 3000."""
    model = env.sim.model
    body = model.body_name2id(env.objects[name].root_body)
    vertices, faces = body_meshes(model, body)
    return sample_faces(vertices, faces, count, np.random.default_rng(seed)).points


def dump_frame(venv, model, cell: str, index: int, seed: int, out: Path, frame_file: Path) -> dict:
    """Reset to `seed` and write the geometry file of one benchmark frame; returns the check numbers."""
    from affordance_vla.sim.rc365_plan_oracle import inner_env

    venv.reset(seed=seed)
    inner = inner_env(venv)
    geom = data.object_geometry(inner, "obj")
    record = rcc.category_truth_record(inner, model, "obj", {"cell": cell, "seed": seed, "index": index})
    truth = np.asarray(record.grasp(record.selected).point, float)
    with np.load(frame_file, allow_pickle=False) as z:
        from_file = np.asarray(z["gt_contact_base"], float)
        scale = json.loads(str(z["describe"])).get("object_scale") or [1.0, 1.0, 1.0]
    np.savez_compressed(
        out / f"{cell}_{index:03d}.npz",
        surface_points=geom.surface.points,
        surface_normals=geom.surface.normals,
        dense_points=dense_mesh_points(inner, "obj"),
        rot=geom.rot,
        pos=geom.pos,
        base_rot=geom.base_rot,
        base_pos=geom.base_pos,
        up=geom.up,
        truth_point_base=truth,
        gt_contact_base_frame_file=from_file,
        object_scale=np.asarray(scale, float),
        seed=seed,
        index=index,
        cell=cell,
        model_name=str(inner.objects["obj"].name),
    )
    return {"cell": cell, "index": index, "seed": seed, "recompute_vs_file_m": float(np.linalg.norm(truth - from_file))}


def run(cfg: dict, work: Path, cells: list[str], out: Path, models: dict, conditions: Path) -> list[dict]:
    from affordance_vla.sim.rc365_variants import load_variants

    out.mkdir(parents=True, exist_ok=True)
    checks = []
    for variant in load_variants(conditions, cells):
        venv = VariantEnv(variant)
        try:
            for index in range(cfg["episodes"]):
                seed = episode_seed(cfg["base_seed"], variant.task, index)
                frame_file = work / cfg["out"] / "frames" / f"{variant.label}_{index:03d}.npz"
                checks.append(dump_frame(venv, models["mug_handle"], variant.label, index, seed, out, frame_file))
                print(checks[-1], flush=True)
        finally:
            venv.close()
    return checks
