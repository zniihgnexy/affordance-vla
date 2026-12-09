"""RoboCasa365 demonstrations: rebuild an episode's kitchen from its saved model and state, render it.

A RoboCasa365 bundle (LeRobot v2.1 layout) holds, besides parquet data and 3 mp4 videos per episode, an
`extras/episode_XXXXXX/` folder with the MuJoCo model (`model.xml.gz`), the flattened simulator state of every
step (`states.npz`) and the episode meta (`ep_meta.json`). That is enough to put the simulator in any recorded
state and render what the videos do not contain: depth and instance segmentation.

Needs the robocasa365 env (envs/server/robocasa365_env.sh): software rendering, no GPU.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
VIDEO_KEY = "observation.images.{cam}"
_GEOM = 5  # mjOBJ_GEOM


def dataset_dir(root: str | Path, task: str, split: str = "target") -> Path:
    """The `lerobot` folder of a downloaded task, e.g. <root>/v1.0/target/atomic/OpenDrawer/<date>/lerobot."""
    hits = sorted(Path(root).glob(f"v1.0/{split}/*/{task}/*/lerobot"))
    if not hits:
        raise FileNotFoundError(f"no {split} bundle of {task} under {root}")
    return hits[-1]


def env_metadata(ds: Path) -> dict:
    """The arguments the demonstrations were recorded with (`env_name`, `env_kwargs`), from the bundle's extras."""
    return json.loads((ds / "extras/dataset_meta.json").read_text())["env_args"]


def _extras(ds: Path, ep: int) -> Path:
    return ds / "extras" / f"episode_{ep:06d}"


def make_env(ds: Path, offscreen: bool = True):
    """The task's environment with the arguments the demonstrations were recorded with, offscreen, no obs.
    `offscreen=False` builds no robosuite render context (the Mac viewer and pictures draw through MuJoCo itself)."""
    import robosuite

    from affordance_vla.sim.rc365_compat import import_robocasa

    import_robocasa()
    meta = env_metadata(ds)
    kwargs = dict(meta["env_kwargs"], env_name=meta["env_name"])
    kwargs.update(has_renderer=False, has_offscreen_renderer=offscreen, use_camera_obs=False)
    return robosuite.make(**kwargs)


def load_episode(ds: Path, ep: int, actions: bool = True) -> dict:
    """states, model xml and meta of an episode from its `extras/` folder; the actions (LeRobot parquet, needs the
    lerobot package) only if asked for."""
    extras = _extras(ds, ep)
    out = dict(
        states=np.load(extras / "states.npz")["states"],
        model=gzip.open(extras / "model.xml.gz", "rb").read().decode("utf-8"),
        ep_meta=json.loads((extras / "ep_meta.json").read_text()),
    )
    if actions:
        import robocasa.utils.lerobot_utils as lu

        out["actions"] = lu.get_episode_actions(ds, ep)
    return out


def reset_to_episode(env, episode: dict) -> None:
    """Rebuild the episode's scene (same layout, style, objects) and set its first state. The same steps as RoboCasa's
    `playback_dataset.reset_to` (model + state branch, robosuite >= 1.4), without importing that script (it needs h5py,
    lerobot and more than the Mac's simulator environment has)."""
    ep_meta = episode["ep_meta"]
    if hasattr(env, "set_attrs_from_ep_meta"):
        env.set_attrs_from_ep_meta(ep_meta)
    elif hasattr(env, "set_ep_meta"):
        env.set_ep_meta(ep_meta)
    env.reset()  # a full reset: reset_from_xml_string only resets softly
    env.reset_from_xml_string(env.edit_model_xml(episode["model"]))
    env.sim.reset()
    env.sim.set_state_from_flattened(episode["states"][0])
    env.sim.forward()
    for update in ("update_sites", "update_state"):
        if hasattr(env, update):
            getattr(env, update)()


def set_state(env, flat_state: np.ndarray) -> None:
    env.sim.set_state_from_flattened(flat_state)
    env.sim.forward()
    if hasattr(env, "update_state"):
        env.update_state()


def instance_names(env) -> dict[int, str]:
    """Body id -> name of the top-level body it belongs to (robot base, a fixture or an object)."""
    model = env.sim.model
    names = {}
    for body in range(model.nbody):
        top = body
        while top != 0 and model.body_parentid[top] != 0:
            top = int(model.body_parentid[top])
        names[body] = model.body_id2name(top) if top else "world"
    return names


def render_view(env, cam: str, size: int = 256, depth: bool = False, seg: bool = False) -> dict:
    """RGB (uint8 HxWx3, upright), optionally metric depth (HxW, metres) and the geom id (HxW, -1 = none)."""
    from robosuite.utils.camera_utils import get_real_depth_map

    out = {"rgb": env.sim.render(height=size, width=size, camera_name=cam)[::-1]}
    if depth:
        _, d = env.sim.render(height=size, width=size, camera_name=cam, depth=True)
        out["depth"] = get_real_depth_map(env.sim, d)[::-1]
    if seg:
        s = env.sim.render(height=size, width=size, camera_name=cam, segmentation=True)[::-1]
        out["geom"] = np.where(s[..., 0] == _GEOM, s[..., 1], -1)
    return out


def body_of_geom(env, geom: np.ndarray) -> np.ndarray:
    """Per-pixel body id from a geom-id image (-1 stays -1)."""
    table = np.append(env.sim.model.geom_bodyid, -1)
    return table[geom]


def read_video(ds: Path, cam: str, ep: int) -> np.ndarray:
    """All frames of one recorded camera of one episode, (T, H, W, 3) uint8."""
    path = next(ds.glob(f"videos/*/{VIDEO_KEY.format(cam=cam)}/episode_{ep:06d}.mp4"))
    try:
        import av
    except ImportError:  # the Mac's simulator env has imageio-ffmpeg instead of PyAV
        import imageio.v2 as imageio

        return np.stack([np.asarray(frame)[..., :3] for frame in imageio.get_reader(str(path), format="FFMPEG")])
    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def category_instances(category: str) -> dict:
    """{registry: {"all": [model.xml paths], "pretrain": [...], "target": [...]}} with RoboCasa's own split rule
    (robocasa/models/objects/kitchen_object_utils.py, sample_kitchen_object): per registry the first
    max(n - 5, ceil(n / 2)) instances are `pretrain`, the rest `target`."""
    import math

    from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES

    out = {}
    for registry, cat in OBJ_CATEGORIES[category].items():
        paths = list(cat.mjcf_paths)
        cut = max(len(paths) - 5, math.ceil(len(paths) / 2))
        out[registry] = {"all": paths, "pretrain": paths[:cut], "target": paths[cut:]}
    return out


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):  # "f a/b/c ..." (1-based); polygons are fanned into triangles
            idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(verts), np.array(faces)


def surface_points(mjcf_path: str | Path, n: int = 2048, seed: int = 0) -> np.ndarray:
    """n points on the visual surface of an object, in the object's own frame in metres (mesh scale and the
    mesh reference rotation of its model.xml applied), by area-weighted sampling of the triangles."""
    import xml.etree.ElementTree as ET

    from scipy.spatial.transform import Rotation

    mjcf_path = Path(mjcf_path)
    parts = []
    for mesh in ET.parse(mjcf_path).getroot().iter("mesh"):
        if not mesh.get("file", "").startswith("visual/"):
            continue
        v, f = _read_obj(mjcf_path.parent / mesh.get("file"))
        scale = np.array([float(x) for x in mesh.get("scale", "1 1 1").split()])
        w, x, y, z = (float(q) for q in mesh.get("refquat", "1 0 0 0").split())
        v = Rotation.from_quat([x, y, z, w]).apply(v * scale)
        parts.append(v[f])  # (F, 3, 3)
    tris = np.concatenate(parts)
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tris), n, p=area / area.sum())
    a, b = rng.random((2, n, 1))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = tris[pick]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])
