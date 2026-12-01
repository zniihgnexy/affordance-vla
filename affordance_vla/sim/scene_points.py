"""Surface points of a MuJoCo scene inside a ball, from the geoms' visual shapes (AFFO-32).

`object_surface.py` samples one object's meshes once, in its body frame. A kitchen scene is different: it holds big
boxes (counter tops, walls) next to small meshes, and the points wanted are only those near the gripper. So every
geom becomes a triangle soup in its own frame (primitives are tessellated, meshes read from the model), is moved into
the world, cut down to the triangles that touch the ball (long triangles are halved until they are short, so a
3 m counter costs only what lies inside the ball), and the rest is sampled in proportion to area. Each point
carries the unit normal of its face (outward for the tessellated primitives and for meshes wound the usual way; the
descriptor only uses the line of the normal, not its sign) and the id of its geom.

Only numpy is used by the functions that take triangles; `model_triangles` reads a MuJoCo model.
"""

from __future__ import annotations

import numpy as np

PLANE, SPHERE, CAPSULE, ELLIPSOID, CYLINDER, BOX, MESH = 0, 2, 3, 4, 5, 6, 7
SEGMENTS = 32  # tessellation of round primitives: the chord is within 0.5% of the radius
INFINITE_PLANE_M = 5.0  # half size given to a plane whose MuJoCo size is 0 (infinite)
MAX_EDGE_M = 0.05  # triangles longer than this are halved while they touch the ball


def _outward(tris: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Triangles of a closed convex solid, each flipped when its normal points towards the centre."""
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    inside = (normal * (tris.mean(axis=1) - centre)).sum(axis=1) < 0
    flipped = tris.copy()
    flipped[inside] = tris[inside][:, [0, 2, 1]]
    return flipped


def box_triangles(half: np.ndarray) -> np.ndarray:
    """(12, 3, 3) triangles of a box with the given half extents, centred at the origin."""
    half = np.asarray(half, dtype=float)
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    faces = []
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        for sign in (-1, 1):
            quad = [c for c in corners if np.sign(c[axis]) == sign]
            quad.sort(key=lambda c: np.arctan2(c[b], c[a]))  # around the face, so the two triangles tile it
            faces += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    return _outward(np.array(faces), np.zeros(3))


def _uv_sphere(radius: float, rings: int = SEGMENTS // 2, segments: int = SEGMENTS) -> np.ndarray:
    theta = np.linspace(0, np.pi, rings + 1)[:, None]
    phi = np.linspace(0, 2 * np.pi, segments + 1)[None, :]
    grid = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta) + 0 * phi], axis=-1)
    grid = grid * radius
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
    first, second = np.stack([a, b, c], axis=2), np.stack([a, c, d], axis=2)
    return np.concatenate([first.reshape(-1, 3, 3), second.reshape(-1, 3, 3)])


def sphere_triangles(radius: float) -> np.ndarray:
    return _outward(_uv_sphere(radius), np.zeros(3))


def ellipsoid_triangles(radii: np.ndarray) -> np.ndarray:
    return _outward(_uv_sphere(1.0) * np.asarray(radii, dtype=float), np.zeros(3))


def cylinder_triangles(radius: float, half_length: float) -> np.ndarray:
    """Cylinder along z, centred at the origin: side and both caps."""
    angle = np.linspace(0, 2 * np.pi, SEGMENTS + 1)
    ring = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    tris = []
    for k in range(SEGMENTS):
        (x0, y0), (x1, y1) = ring[k], ring[k + 1]
        lo0, lo1 = [x0, y0, -half_length], [x1, y1, -half_length]
        hi0, hi1 = [x0, y0, half_length], [x1, y1, half_length]
        tris += [[lo0, lo1, hi1], [lo0, hi1, hi0], [[0, 0, -half_length], lo1, lo0], [[0, 0, half_length], hi0, hi1]]
    return _outward(np.array(tris, dtype=float), np.zeros(3))


def capsule_triangles(radius: float, half_length: float) -> np.ndarray:
    """Capsule along z: a cylinder of the given half length with a hemisphere on each end."""
    tris = cylinder_triangles(radius, half_length)
    sphere = _uv_sphere(radius)
    up = sphere[sphere.mean(axis=1)[:, 2] > 0] + [0, 0, half_length]
    down = sphere[sphere.mean(axis=1)[:, 2] < 0] - [0, 0, half_length]
    return np.concatenate([tris, _outward(up, np.array([0, 0, half_length])), _outward(down, [0, 0, -half_length])])


def plane_triangles(half_x: float, half_y: float) -> np.ndarray:
    hx, hy = (half_x or INFINITE_PLANE_M), (half_y or INFINITE_PLANE_M)
    quad = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], dtype=float)
    return np.array([[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]])


def primitive_triangles(geom_type: int, size: np.ndarray) -> np.ndarray:
    """Triangles of a MuJoCo primitive in the geom's frame."""
    if geom_type == BOX:
        return box_triangles(size[:3])
    if geom_type == SPHERE:
        return sphere_triangles(size[0])
    if geom_type == CYLINDER:
        return cylinder_triangles(size[0], size[1])
    if geom_type == CAPSULE:
        return capsule_triangles(size[0], size[1])
    if geom_type == ELLIPSOID:
        return ellipsoid_triangles(size[:3])
    if geom_type == PLANE:
        return plane_triangles(size[0], size[1])
    raise ValueError(f"geom type {geom_type} has no tessellation")


def model_triangles(model, geom: int) -> np.ndarray:
    """(F, 3, 3) triangles of one MuJoCo geom in its own frame (a mesh geom's vertices are already in that frame)."""
    if model.geom_type[geom] != MESH:
        return primitive_triangles(int(model.geom_type[geom]), np.asarray(model.geom_size[geom], dtype=float))
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    first, faces = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    vertices = np.asarray(model.mesh_vert[start : start + count], dtype=float)
    return vertices[np.asarray(model.mesh_face[first : first + faces])]


def crop_triangles(tris: np.ndarray, centre: np.ndarray, radius: float, max_edge: float = MAX_EDGE_M) -> np.ndarray:
    """The triangles (world frame) that can touch the ball, every one with edges of at most `max_edge`.

    A triangle whose box misses the ball's box is dropped; one with a longer edge is cut in two at the middle of
    its longest edge, and the halves go through the same test."""
    lo, hi = np.asarray(centre) - radius, np.asarray(centre) + radius
    out, todo = [], np.asarray(tris, dtype=float)
    while len(todo):
        todo = todo[(todo.max(axis=1) >= lo).all(axis=1) & (todo.min(axis=1) <= hi).all(axis=1)]
        edges = np.linalg.norm(todo - np.roll(todo, -1, axis=1), axis=2)  # edge k joins vertex k and k+1
        short = edges.max(axis=1) <= max_edge
        out.append(todo[short])
        long_tris, long_edges = todo[~short], edges[~short]
        if not len(long_tris):
            break
        k = long_edges.argmax(axis=1)
        rows = np.arange(len(long_tris))
        v0, v1, v2 = (long_tris[rows, (k + i) % 3] for i in range(3))
        mid = 0.5 * (v0 + v1)
        todo = np.concatenate([np.stack([v0, mid, v2], axis=1), np.stack([mid, v1, v2], axis=1)])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def sample_triangles(tris: np.ndarray, density: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Points on the triangles (about `density` per square metre, uniform over area) and their face normals."""
    if not len(tris):
        return np.zeros((0, 3)), np.zeros((0, 3))
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    valid = area > 1e-12
    tris, cross, area = tris[valid], cross[valid], area[valid]
    count = int(np.ceil(area.sum() * density))
    if count == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    pick = rng.choice(len(tris), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    fold = u + v > 1
    u[fold], v[fold] = 1 - u[fold], 1 - v[fold]
    corner = tris[pick]
    points = corner[:, 0] + u[:, None] * (corner[:, 1] - corner[:, 0]) + v[:, None] * (corner[:, 2] - corner[:, 0])
    return points, cross[pick] / np.linalg.norm(cross[pick], axis=1, keepdims=True)


class SceneSurface:
    """Samples a model's chosen geoms inside a ball; the triangle soups of the geoms are read once."""

    def __init__(self, model, geoms: np.ndarray):
        self.model, self.geoms = model, np.asarray(geoms, dtype=int)
        self._local: dict[int, np.ndarray] = {}

    def _triangles(self, geom: int) -> np.ndarray:
        if geom not in self._local:
            self._local[geom] = model_triangles(self.model, geom)
        return self._local[geom]

    def candidates(self, data, centre: np.ndarray, radius: float) -> np.ndarray:
        """Geoms whose bounding sphere reaches the ball."""
        reach = np.linalg.norm(data.geom_xpos[self.geoms] - centre, axis=1) - self.model.geom_rbound[self.geoms]
        infinite = self.model.geom_type[self.geoms] == PLANE
        return self.geoms[(reach <= radius) | infinite]

    def sample(self, data, centre: np.ndarray, radius: float, density: float, seed: int):
        """(points (N, 3) world frame, normals (N, 3), geom ids (N,)) of the surface within `radius` of `centre`."""
        rng = np.random.default_rng(seed)
        points, normals, ids = [], [], []
        for geom in self.candidates(data, centre, radius):
            rot, pos = data.geom_xmat[geom].reshape(3, 3), data.geom_xpos[geom]
            world = self._triangles(geom) @ rot.T + pos
            p, n = sample_triangles(crop_triangles(world, centre, radius), density, rng)
            near = np.linalg.norm(p - centre, axis=1) <= radius
            points.append(p[near])
            normals.append(n[near])
            ids.append(np.full(int(near.sum()), geom, dtype=np.int32))
        if not points:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int32)
        return np.concatenate(points), np.concatenate(normals), np.concatenate(ids)
