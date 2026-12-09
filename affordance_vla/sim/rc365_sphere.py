"""Replay one interaction event of a RoboCasa365 demonstration and record the 3D interaction descriptor around the
gripper at five moments (AFFO-32). The geometry maths is in `affordance_vla/plan/rc365_interaction.py` and
`affordance_vla/sim/scene_points.py`; this module reads the simulator. `rc365_scan.py` is not touched: the events
(grasp of an object, touch of a part) and their steps come from its extraction (`extract_v1`), and the extra
replay here is a window of 2 x `WINDOW_STEPS` + 1 steps around each of them. CPU only.

The window is replayed state by state (`robocasa365.set_state`). At each moment of `OFFSETS` (steps relative to the
event step t0; 20 Hz) the descriptor is computed in that moment's gripper frame; at every step of the window the
poses of the gripper, the target and the robot base and the target joint's value are recorded (the motion part S5).

What is read from the simulator:
- the scene surface: visual geoms (no contact type) of everything that is not the robot or the gripper;
- the gripper surface: the visual geoms of finger 1, finger 2 and the hand;
- the target: the object's root body (grasp) or the part's body (touch) and everything below it;
- contacts: MuJoCo contacts between a finger geom and a target geom, with `mj_contactForce`. The replay sets
  positions and velocities only, not the controls, so the force is what the solver finds for the stored state; the
  contact positions and normals are exact, the force magnitudes are an estimate (see the record);
- clearance: `mj_geomDistance` between the collision geoms of each finger and of the hand and every other
  collision geom of the scene, capped at `CLEARANCE_CAP_M`.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.plan import rc365_interaction as ia
from affordance_vla.sim import rc365_scan as scan
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.scene_points import SceneSurface

OFFSETS = (-20, -10, 0, 10, 20)  # steps relative to the event step: -1 s, -0.5 s, contact, +0.5 s, +1 s at 20 Hz
WINDOW_STEPS = 20
SCENE_DENSITY = 40_000  # surface points per square metre of the scene (5 mm spacing)
FINGER_DENSITY = 160_000  # of the gripper's fingers (2.5 mm spacing)
GRIP_CAP = 2000  # gripper surface points stored per moment (the finger distances use all of them)
HAND_RADIUS_M = 0.12  # the hand and fingers are sampled within this distance of the fingertip middle
CLEARANCE_REACH_M = 0.5  # collision geoms farther than this from the gripper are not asked for their distance
ROBOT_PREFIXES = ("robot0", scan.GRIPPER)
PARTS = ("finger1", "finger2", "hand")
HANDLE_JOINT = "handle_joint"  # a faucet handle body also holds a water-temperature joint; this is the on/off one


def subtree(model, root: int) -> np.ndarray:
    """Body ids of `root` and everything below it."""
    parent = np.asarray(model.body_parentid)
    inside = np.zeros(model.nbody, dtype=bool)
    inside[root] = True
    for body in range(root + 1, model.nbody):  # a child always has a higher id than its parent
        inside[body] = inside[parent[body]]
    return np.flatnonzero(inside)


def joint_name(model, joint: int) -> str:
    """Name of a joint of a robosuite model wrapper or of a raw MuJoCo model."""
    return (model.joint_id2name(joint) if hasattr(model, "joint_id2name") else model.joint(joint).name) or ""


def part_joint(model, body: int) -> int | None:
    """The joint that moves a part: the body's own hinge or slide joint (the on/off `handle_joint` when it has two),
    else the first one above it."""
    own = [
        j
        for j in range(model.body_jntadr[body], model.body_jntadr[body] + model.body_jntnum[body])
        if model.jnt_type[j] in (scan.SLIDE, scan.HINGE)
    ]
    named = [j for j in own if joint_name(model, j).endswith(HANDLE_JOINT)]
    if named or own:
        return int((named or own)[0])
    return scan._joint_above(model, body)


class SphereRig(scan.Rig):
    """`Rig` plus the geom sets the descriptor needs, for one target body."""

    def __init__(self, env, target_body: int):
        super().__init__(env)
        import mujoco

        self.mj, self.raw_model, self.raw_data = mujoco, env.sim.model._model, env.sim.data._data
        model = self.model
        geoms = np.arange(model.ngeom)
        bodies = [model.body_id2name(b) or "" for b in model.geom_bodyid]
        robot = np.array([n.startswith(ROBOT_PREFIXES) for n in bodies])
        solid = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        under = np.isin(model.geom_bodyid, subtree(model, target_body))
        self.target_geoms = geoms[under & ~robot]
        self.scene_geoms = geoms[~solid & ~robot & (model.geom_rgba[:, 3] > 0)]
        self.collision_other = geoms[solid & ~robot & ~under]
        self.collision_target = geoms[solid & ~robot & under]
        self.is_target = under
        self.surface = SceneSurface(model, self.scene_geoms)
        names = [model.geom_id2name(g) or "" for g in geoms]
        gripper = {p: [g for g, n in enumerate(names) if n.startswith(f"{scan.GRIPPER}_{p}")] for p in PARTS}
        visual = set(geoms[~solid].tolist())
        self.grip_visual = SceneSurface(model, np.array([g for p in PARTS for g in gripper[p] if g in visual]))
        self.grip_part = {g: i for i, p in enumerate(PARTS) for g in gripper[p]}
        self.grip_collision = [np.array([g for g in gripper[p] if solid[g]]) for p in PARTS]

    def frame(self) -> tuple[np.ndarray, np.ndarray]:
        """Origin (middle of the fingertips) and axes (columns: closing, y, approach) of the gripper in the world."""
        pose = self.gripper_pose()
        return pose["grasp_centre"], pose["ee_rot"].reshape(3, 3)

    def contact_records(self, origin: np.ndarray, rot: np.ndarray) -> dict:
        """Contacts between a finger and the target in the gripper frame: position, normal (finger to target),
        normal force and which finger."""
        g1, g2, pos = self.contacts()
        n = len(g1)
        rows = []
        for k in range(n):
            a, b = int(g1[k]), int(g2[k])
            for finger, target, sign in ((a, b, 1.0), (b, a, -1.0)):
                if finger in self.finger_set and self.is_target[target] and target not in self.finger_set:
                    force = np.zeros(6)
                    self.mj.mj_contactForce(self.raw_model, self.raw_data, k, force)
                    normal = sign * self.data.contact.frame[k][:3]
                    rows.append((pos[k], normal, force[0], int(finger in self.finger[1])))
        if not rows:
            return {
                "contact_pos": np.zeros((0, 3)),
                "contact_normal": np.zeros((0, 3)),
                "contact_force": np.zeros(0),
                "contact_finger": np.zeros(0, dtype=np.uint8),
            }
        p, nrm, f, which = zip(*rows)
        return {
            "contact_pos": ia.to_frame(np.array(p), origin, rot),
            "contact_normal": ia.vector_to_frame(np.array(nrm), rot),
            "contact_force": np.array(f),
            "contact_finger": np.array(which, dtype=np.uint8),
        }

    @property
    def finger_set(self) -> set[int]:
        return set(self.fingers.tolist())

    def clearance(self, origin: np.ndarray) -> np.ndarray:
        """Distance from finger 1, finger 2 and the hand to the nearest non-target collision geom, capped."""
        geoms = self.collision_other
        reach = np.linalg.norm(self.data.geom_xpos[geoms] - origin, axis=1) - self.model.geom_rbound[geoms]
        near = geoms[(reach <= CLEARANCE_REACH_M) | (self.model.geom_type[geoms] == 0)]
        out = np.full(3, ia.CLEARANCE_CAP_M)
        fromto = np.zeros(6)
        for i, mine in enumerate(self.grip_collision):
            for a in mine:
                for b in near:
                    d = self.mj.mj_geomDistance(
                        self.raw_model, self.raw_data, int(a), int(b), ia.CLEARANCE_CAP_M, fromto
                    )
                    out[i] = min(out[i], d)
        return out


def grip_surface(rig: SphereRig, origin: np.ndarray, rot: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Surface points of the fingers and the hand in the gripper frame and the part (0, 1 fingers; 2 hand) of each."""
    world, _, ids = rig.grip_visual.sample(rig.data, origin, HAND_RADIUS_M, FINGER_DENSITY, seed)
    part = np.array([rig.grip_part[int(g)] for g in ids], dtype=np.uint8)
    return ia.to_frame(world, origin, rot), part


def moment(rig: SphereRig, seed: int) -> dict:
    """The descriptor arrays of the simulator's current state (see `rc365_interaction`)."""
    origin, rot = rig.frame()
    world, normals, geoms = rig.surface.sample(rig.data, origin, ia.R_MAX_M, SCENE_DENSITY, seed)
    points = ia.to_frame(world, origin, rot)
    normals = ia.orient_to_centre(points, ia.vector_to_frame(normals, rot))
    is_target = rig.is_target[geoms]
    grip, part = grip_surface(rig, origin, rot, seed)
    fingers = grip[part < 2]
    finger_dist = ia.finger_distance(points, fingers)
    iface, to_target = ia.interaction_surface(points[is_target], fingers, seed=seed)
    keep = np.arange(len(points))
    if len(points) > ia.POINT_CAP:
        keep = np.sort(np.random.default_rng(seed).choice(len(points), ia.POINT_CAP, replace=False))
    grip_keep = np.arange(len(grip))
    if len(grip) > GRIP_CAP:
        grip_keep = np.sort(np.random.default_rng(seed).choice(len(grip), GRIP_CAP, replace=False))
    out = {
        "points": points[keep].astype(np.float16),
        "normals": normals[keep].astype(np.float16),
        "is_target": is_target[keep],
        "finger_dist": finger_dist[keep].astype(np.float16),
        "geom": geoms[keep],
        "grip_points": grip[grip_keep].astype(np.float16),
        "grip_part": part[grip_keep],
        "iface_points": iface.astype(np.float32),
        "iface_to_target": to_target.astype(np.float32),
        "clearance": rig.clearance(origin).astype(np.float32),
        "origin_world": origin,
        "rot_world": rot,
    }
    for name, value in rig.contact_records(origin, rot).items():
        out[name] = value.astype(np.float32) if value.dtype.kind == "f" else value
    return out


def _track(rig: SphereRig, target_body: int, joint: int | None) -> dict:
    origin, rot = rig.frame()
    base_pos, base_rot = rig.pose(rig.base)
    pos, mat = rig.pose(target_body)
    row = {
        "centre": origin,
        "rot": rot,
        "base_pos": base_pos,
        "base_rot": base_rot.reshape(3, 3),
        "target_pos": pos,
        "target_rot": mat.reshape(3, 3),
    }
    if joint is not None:
        row["q"] = float(rig.data.qpos[rig.model.jnt_qposadr[joint]])
        row["axis"] = rig.data.xaxis[joint].copy()
    return row


def replay_event(env, episode: dict, step: int, target_body: int, with_joint: bool, seed: int) -> tuple[dict, dict]:
    """Moments at `step` + OFFSETS (those inside the episode) and the window's tracks. Returns a dict of arrays
    (`m<k>_<name>` for moment k, `track_<name>` with the window steps on the first axis, `track_step`,
    `moment_valid` (5,)) and a dict of facts (the joint's name, type and range)."""
    rig = SphereRig(env, target_body)
    joint = part_joint(rig.model, target_body) if with_joint else None
    steps = len(episode["states"])
    window = [t for t in range(step - WINDOW_STEPS, step + WINDOW_STEPS + 1) if 0 <= t < steps]
    out, tracks = {}, []
    valid = np.zeros(len(OFFSETS), dtype=bool)
    for t in window:
        rc.set_state(env, episode["states"][t])
        tracks.append(_track(rig, target_body, joint))
        if t - step in OFFSETS:
            k = OFFSETS.index(t - step)
            out.update({f"m{k}_{name}": value for name, value in moment(rig, seed + k).items()})
            valid[k] = True
    out["moment_valid"] = valid
    out["track_step"] = np.array(window)
    for name in tracks[0]:
        out[f"track_{name}"] = np.array([row[name] for row in tracks])
    info = {}
    if joint is not None:
        info = {
            "joint": joint_name(rig.model, joint),
            "joint_type": int(rig.model.jnt_type[joint]),
            "joint_range": rig.model.jnt_range[joint].tolist(),
        }
    return out, info
