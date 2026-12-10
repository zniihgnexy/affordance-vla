"""Can the task still be done in a variant scene? Demonstration replay with the object or handle swapped (AFFO-62).

A pretrain demonstration's scene is rebuilt from its `ep_meta` with the variant's object instance, object scale or
cabinet handle put in, its first simulator state is set (so every body starts where it did in the demonstration, the
swapped object at the old object's pose) and its recorded actions are replayed open loop; the task's own success check
is read after every step. A replay is a weak test (a demonstration cannot adapt to a new shape), so it is read against
the replay of the same demonstrations with nothing swapped (the seen cell). `goal_variant` is the other test.
The demonstrations were recorded with an older robot model (the mobile base's forward axis differs from the evaluation
environment's), so the scene is built with the variant's fixtures and objects and the robot, its actuators and sensors
are taken from the demonstration's own model XML, and fixtures RoboCasa places at random stand where they stood; with
nothing swapped this reproduces the plain replay of `robocasa365`.
Needs the robocasa365 environment with the lerobot package (envs/server/project_env.sh rc365).
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from affordance_vla.sim import rc365_variants as rv
from affordance_vla.sim.robocasa365 import category_instances, dataset_dir, load_episode, make_env


def target_instances(category: str) -> list[str]:
    """Keys of the category's `target` split (RoboCasa's rule), over all registries."""
    return [rv.instance_key(p) for reg in category_instances(category).values() for p in reg["target"]]


def episode_instance(variant: rv.Variant, index: int) -> str | None:
    """The instance a demonstration's object is swapped for: the cell's own, a target one (cycled) for B, or none."""
    if variant.instance:
        return variant.instance
    if variant.base == "B" and variant.category:
        pool = target_instances(variant.category)
        return pool[index % len(pool)]
    return None


def varied_meta(ep_meta: dict[str, Any], variant: rv.Variant, index: int, robocasa_pkg: Path) -> dict[str, Any]:
    """A copy of a demonstration's meta with the variant's object / handle put in (a plain variant changes nothing)."""
    meta = copy.deepcopy(ep_meta)
    instance = episode_instance(variant, index)
    for cfg in meta["object_cfgs"]:
        if variant.category and cfg["name"] == "obj" and (instance or variant.object_scale):
            if instance:
                cfg["info"]["mjcf_path"] = rv._instance_path(variant.category, instance)
            if variant.object_scale:
                cfg["object_scale"] = list(variant.object_scale)
    handle = variant.handle_for(index)
    if handle:
        from affordance_vla.analysis.s4_0_handles import style_file

        style = yaml.safe_load(style_file(robocasa_pkg, int(meta["style_id"])).read_text())
        meta["style_id"] = rv.swap_handle(style, handle)
    return meta


ROBOT_BODIES = ("robot0_base", "left_eef_target", "right_eef_target")
ROBOT_ASSETS = ("robot0", "gripper0", "mobilebase0")
ROBOT_SECTIONS = ("actuator", "sensor", "tendon", "equality", "contact")


def with_demo_robot(scene_xml: str, demo_xml: str) -> str:
    """`scene_xml` (the variant's kitchen) with the robot of `demo_xml` (bodies, assets, actuators, sensors) put in, and
    every top-level body at the pose it had in the demonstration."""
    scene, demo = ET.fromstring(scene_xml), ET.fromstring(demo_xml)
    scene_world, demo_world = scene.find("worldbody"), demo.find("worldbody")
    for name in ROBOT_BODIES:
        old = next(b for b in scene_world if b.get("name") == name)
        new = next(b for b in demo_world if b.get("name") == name)
        scene_world.insert(list(scene_world).index(old), new)
        scene_world.remove(old)
    demo_by_name = {b.get("name"): b for b in demo_world if b.tag == "body"}
    for body in scene_world:  # fixtures RoboCasa places at random (coffee machine, accessories) stand where they stood
        twin = demo_by_name.get(body.get("name"))
        if body.tag == "body" and twin is not None and body.get("name") not in ROBOT_BODIES:
            for key in ("pos", "quat", "euler"):
                body.attrib.pop(key, None)
                if twin.get(key) is not None:
                    body.set(key, twin.get(key))
    scene_asset, demo_asset = scene.find("asset"), demo.find("asset")
    for element in [e for e in scene_asset if (e.get("name") or "").startswith(ROBOT_ASSETS)]:
        scene_asset.remove(element)
    scene_asset.extend(e for e in demo_asset if (e.get("name") or "").startswith(ROBOT_ASSETS))
    for section in ROBOT_SECTIONS:
        old, new = scene.find(section), demo.find(section)
        if old is not None and new is not None:
            old[:] = list(new)
    return ET.tostring(scene, encoding="unicode")


def build_variant_scene(env: Any, episode: dict, variant: rv.Variant, index: int, robocasa_pkg: Path) -> None:
    """Build the variant's scene (demonstration robot and fixture poses) and set the demonstration's first state."""
    rv.STATE.variant, rv.STATE.seed = variant, index
    if variant.handle_scale:
        rv._patch_handle_scale()
    meta = varied_meta(episode["ep_meta"], variant, index, robocasa_pkg)
    (env.set_attrs_from_ep_meta if hasattr(env, "set_attrs_from_ep_meta") else env.set_ep_meta)(meta)
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(with_demo_robot(env.model.get_xml(), episode["model"])))
    set_state(env, episode["states"][0])


def set_state(env: Any, flat_state: np.ndarray) -> None:
    env.sim.reset()
    env.sim.set_state_from_flattened(flat_state)
    env.sim.forward()
    for update in ("update_sites", "update_state"):
        if hasattr(env, update):
            getattr(env, update)()


def replay_variant(env: Any, episode: dict, variant: rv.Variant, index: int, robocasa_pkg: Path) -> dict[str, Any]:
    """Replay one demonstration in the variant's scene; returns success, the first success step and the steps run."""
    build_variant_scene(env, episode, variant, index, robocasa_pkg)
    first = None
    for step, action in enumerate(episode["actions"], start=1):
        env.step(np.asarray(action))
        if env._check_success():
            first = step
            break
    return {"success": first is not None, "first_success_step": first, "steps": step,
            "demo_steps": len(episode["actions"])}


SETTLE_STEPS = 10  # zero-action steps after setting the goal state: the placed object must stay accepted


def goal_variant(env: Any, episode: dict, variant: rv.Variant, index: int, robocasa_pkg: Path) -> dict[str, Any]:
    """Is the task's own success check met when the demonstration's LAST state is put into the variant's scene?

    The swapped / stretched object (or the variant's handle) is put at the pose the demonstration ended in; the check is
    read at once and again after `SETTLE_STEPS` steps without motion. It says whether the goal can hold for this object
    (a taller mug under the dispenser, a drawer opened with another handle), not whether the robot can get there.
    """
    build_variant_scene(env, episode, variant, index, robocasa_pkg)
    set_state(env, episode["states"][-1])
    at_once = bool(env._check_success())
    zero = np.zeros_like(np.asarray(episode["actions"][0]))
    zero[6] = np.asarray(episode["actions"][-1])[6]  # keep the last gripper command
    for _ in range(SETTLE_STEPS):
        env.step(zero)
    return {"success": bool(env._check_success()), "at_once": at_once}


MODES = {"replay": replay_variant, "goal": goal_variant}


def run_cell(data_root: Path, robocasa: Path, variant: rv.Variant, indices: list[int], mode: str = "replay",
             split: str = "pretrain") -> list[dict]:
    """`mode` ("replay" or "goal") of demonstrations `indices` of the variant's task under the variant."""
    ds = dataset_dir(data_root, variant.task, split)
    env = make_env(ds, offscreen=False)
    rows = []
    try:
        for index in indices:
            episode = load_episode(ds, index, actions=True)
            try:
                row = MODES[mode](env, episode, variant, index, robocasa)
            except Exception as exc:  # a scene that cannot be built counts as not completable, with the reason
                row = {"success": False, "first_success_step": None, "steps": 0,
                       "error": f"{type(exc).__name__}: {exc}"}
            rows.append({"cell": variant.label, "demo": index, **row})
    finally:
        env.close()
    return rows
