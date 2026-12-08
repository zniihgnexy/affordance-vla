"""The shape of a drawer handle read from its collision geoms: is it a closed-loop bar, and where are the bar and the
posts (AFFO-45; numpy only, no simulator).

Input: the handle body's collision geoms in the BODY frame (`Prim`: MuJoCo type, size, position, quaternion) and the
direction in which the drawer opens, in the same frame. The geoms are rasterised (`RES_M` voxels), so a handle made of
any mix of boxes, cylinders, spheres and capsules is read the same way, however the model splits it into geoms.

Axes of the result: `out` (the opening direction; the bar is at the outer end), `bar` (the long axis of the handle
across the opening direction) and `wid` (the third). All are unit vectors in the body frame; `bar` and `wid` have
their sign fixed (first non-zero component positive) and `out` has the sign of the opening direction. Coordinates `t`
(along `out`, increasing outwards), `l` (along `bar`) and `w` (along `wid`) are measured from the body origin.

A handle is a RING (a closed-loop bar: a bar held by posts that close a loop with the panel) when the bar is at least
`MIN_BAR_M` long and, along it, there is a WINDOW: a stretch of at least `MIN_WINDOW_M` where the bar is at least
`MIN_GAP_M` away from the panel plane, with a post (no free depth) on both sides. A bar may overhang the posts; a bar
on a solid backing, a block or a knob has no window. The window with the longest span is the loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RES_M = 0.001  # voxel size
MIN_GAP_M = 0.005  # a bar this far from the panel plane at its middle leaves room for a loop
MIN_WINDOW_M = 0.03  # the loop between two posts is at least this long
MAX_HOLE = 3  # a seam this many voxels wide between two geoms does not interrupt the bar
MIN_BAR_M = 0.06  # shorter than this it is a knob, not a bar
AXIS_TOL = 0.9  # the opening direction must be this close to a body axis

BOX, CYLINDER, SPHERE, CAPSULE, ELLIPSOID = 6, 5, 2, 3, 4


@dataclass(frozen=True)
class Prim:
    type: int
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z
    aabb: tuple[float, ...] | None = None  # (centre xyz, half xyz) in the geom frame, for meshes (treated as a box)


@dataclass
class HandleShape:
    is_ring: bool
    reason: str  # why it is not (or "ring")
    out: list[float] = field(default_factory=list)
    bar: list[float] = field(default_factory=list)
    wid: list[float] = field(default_factory=list)
    bar_centre: list[float] = field(default_factory=list)  # body frame, middle of the bar's centre line
    bar_length: float = 0.0  # end to end of the handle along `bar`, metres
    bar_thickness_out: float = 0.0  # at the middle, along `out`
    bar_width: float = 0.0  # at the middle, along `wid`
    gap: float = 0.0  # free depth between the bar's inner face and the panel plane at the middle
    post_spacing: float = 0.0  # free span between the two posts (the window), along `bar`
    window_centre: float = 0.0  # l of the window's middle
    middle_open: bool = False  # the bar's middle lies inside the window (no web or post there)
    panel_t: float = 0.0  # t of the panel plane (the innermost face of the handle)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def inside(prim: Prim, points: np.ndarray) -> np.ndarray:
    """Which of the (n, 3) points (body frame) are inside the geom."""
    local = (points - np.asarray(prim.pos)) @ quat_to_mat(prim.quat)  # = R^T (x - pos), row-wise
    s = prim.size
    if prim.aabb is not None:
        c, h = np.asarray(prim.aabb[:3]), np.asarray(prim.aabb[3:])
        return np.all(np.abs(local - c) <= h, axis=1)
    if prim.type == BOX:
        return np.all(np.abs(local) <= np.asarray(s), axis=1)
    if prim.type == CYLINDER:
        return (np.hypot(local[:, 0], local[:, 1]) <= s[0]) & (np.abs(local[:, 2]) <= s[1])
    if prim.type == SPHERE:
        return np.linalg.norm(local, axis=1) <= s[0]
    if prim.type == CAPSULE:
        z = np.clip(local[:, 2], -s[1], s[1])
        return np.linalg.norm(local - np.stack([0 * z, 0 * z, z], axis=1), axis=1) <= s[0]
    if prim.type == ELLIPSOID:
        return np.sum((local / np.asarray(s)) ** 2, axis=1) <= 1.0
    raise ValueError(f"geom type {prim.type} cannot be rasterised")


def _extent(prim: Prim) -> tuple[np.ndarray, np.ndarray]:
    """A bounding box (lo, hi) of the geom in the body frame."""
    s = np.asarray(prim.size, dtype=float)
    if prim.aabb is not None:
        centre, half = np.asarray(prim.aabb[:3]), np.asarray(prim.aabb[3:])
    elif prim.type == BOX or prim.type == ELLIPSOID:
        centre, half = np.zeros(3), s
    elif prim.type == CYLINDER:
        centre, half = np.zeros(3), np.array([s[0], s[0], s[1]])
    elif prim.type == SPHERE:
        centre, half = np.zeros(3), np.full(3, s[0])
    else:  # capsule
        centre, half = np.zeros(3), np.array([s[0], s[0], s[0] + s[1]])
    rot = quat_to_mat(prim.quat)
    reach = np.abs(rot) @ half
    mid = np.asarray(prim.pos) + rot @ centre
    return mid - reach, mid + reach


def rasterise(prims: list[Prim]) -> tuple[np.ndarray, np.ndarray]:
    """Boolean occupancy grid (nx, ny, nz) of the union of the geoms and the body-frame coordinate of voxel 0."""
    lo = np.min([_extent(p)[0] for p in prims], axis=0) - RES_M
    hi = np.max([_extent(p)[1] for p in prims], axis=0) + RES_M
    axes = [np.arange(lo[i], hi[i], RES_M) + RES_M / 2 for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    occupied = np.zeros(len(grid), dtype=bool)
    for p in prims:
        occupied |= inside(p, grid)
    return occupied.reshape(len(axes[0]), len(axes[1]), len(axes[2])), np.array([a[0] for a in axes])


def _fix_sign(v: np.ndarray) -> np.ndarray:
    for x in v:
        if abs(x) > 1e-6:
            return v if x > 0 else -v
    return v


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[False], mask, [False]])
    starts, ends = np.flatnonzero(~padded[:-1] & padded[1:]), np.flatnonzero(padded[:-1] & ~padded[1:])
    return list(zip(starts.tolist(), ends.tolist()))


def analyse(prims: list[Prim], out_dir) -> HandleShape:
    """Read the handle's shape; `out_dir` is the opening direction in the body frame (it need not be unit)."""
    if not prims:
        return HandleShape(False, "no collision geoms")
    out_dir = np.asarray(out_dir, dtype=float)
    a_out = int(np.argmax(np.abs(out_dir)))
    if abs(out_dir[a_out]) / np.linalg.norm(out_dir) < AXIS_TOL:
        return HandleShape(False, "the opening direction is not along a body axis of the handle")
    occ, origin = rasterise(prims)
    sign = 1.0 if out_dir[a_out] > 0 else -1.0
    others = [i for i in range(3) if i != a_out]
    extent = {i: np.ptp(np.flatnonzero(occ.any(axis=tuple(j for j in range(3) if j != i)))) for i in others}
    a_bar = max(others, key=lambda i: extent[i])
    a_wid = [i for i in others if i != a_bar][0]
    g = np.transpose(occ, (a_out, a_bar, a_wid))  # (t, l, w)
    t0 = origin[a_out]
    if sign < 0:  # t increases outwards: flip the axis, the coordinate of voxel k becomes -(origin + (n-1-k) res)
        g = g[::-1]
        t0 = -(origin[a_out] + (occ.shape[a_out] - 1) * RES_M)
    nt, nl, nw = g.shape
    def t_of(k):
        return t0 + k * RES_M

    def l_of(k):
        return origin[a_bar] + k * RES_M

    def w_of(k):
        return origin[a_wid] + k * RES_M

    t_all = np.flatnonzero(g.any(axis=(1, 2)))
    t_lo = int(t_all[0])
    l_any = g.any(axis=(0, 2))
    l_idx = np.flatnonzero(l_any)
    l_lo, l_hi = int(l_idx[0]), int(l_idx[-1])
    unit_axes = {"out": np.eye(3)[a_out] * sign, "bar": np.eye(3)[a_bar], "wid": np.eye(3)[a_wid]}
    shape = HandleShape(False, "", **{k: v.tolist() for k, v in unit_axes.items()})
    shape.bar_length, shape.panel_t = (l_hi - l_lo + 1) * RES_M, float(t_of(t_lo) - RES_M / 2)
    if shape.bar_length < MIN_BAR_M:
        shape.reason = f"handle length {shape.bar_length * 100:.1f} cm is below {MIN_BAR_M * 100:.0f} cm (a knob)"
        return shape
    gap = np.zeros(nl)  # free depth behind the bar, per l (0 where a post or backing touches the panel plane)
    bar_run = {}
    for l in range(l_lo, l_hi + 1):  # noqa: E741
        if not l_any[l]:
            hole = l_any[max(l - MAX_HOLE, l_lo) : l + MAX_HOLE + 1]
            if hole[0] and hole[-1] and l - MAX_HOLE >= l_lo and l + MAX_HOLE <= l_hi:  # a seam between two geoms
                continue
            shape.reason = "the handle is interrupted along its length: no bar"
            return shape
        t_top = int(np.flatnonzero(g[:, l, :].any(axis=1))[-1])  # the outermost solid at this l
        w_idx = np.flatnonzero(g[t_top, l, :])
        w_c = int((w_idx[0] + w_idx[-1]) // 2)
        if not g[t_top, l, w_c]:  # the middle of the outermost face is empty (two separate pieces): take a solid voxel
            w_c = int(w_idx[len(w_idx) // 2])
        b0, b1 = next(r for r in _runs(g[:, l, w_c]) if r[0] <= t_top < r[1])
        bar_run[l] = (b0, b1, w_c)
        gap[l] = max(0, b0 - t_lo) * RES_M
    open_l = gap >= MIN_GAP_M
    windows = [(a, b) for a, b in _runs(open_l[l_lo : l_hi + 1])]
    windows = [(a + l_lo, b + l_lo) for a, b in windows if a > 0 and b < l_hi - l_lo + 1]  # enclosed by posts
    windows = [w for w in windows if (w[1] - w[0]) * RES_M >= MIN_WINDOW_M]
    if not windows:
        shape.reason = "no loop: no window between two posts (a solid handle, a backing plate or a block)"
        return shape
    a, b = max(windows, key=lambda w: w[1] - w[0])
    lw = (a + b - 1) // 2
    b0, b1, w_c = bar_run[lw]
    w_line = g[b0:b1, lw, :].any(axis=0)
    wr = [r for r in _runs(w_line) if r[0] <= w_c < r[1]]
    l_mid = (l_lo + l_hi) // 2
    bar_pos = np.zeros(3)
    bar_pos[a_out], bar_pos[a_bar], bar_pos[a_wid] = sign * t_of((b0 + b1 - 1) / 2), l_of(l_mid), w_of(w_c)
    shape.bar_centre = bar_pos.tolist()
    shape.bar_thickness_out = (b1 - b0) * RES_M
    shape.bar_width = (wr[0][1] - wr[0][0]) * RES_M if wr else 0.0
    shape.gap, shape.post_spacing = float(gap[lw]), (b - a) * RES_M
    shape.window_centre, shape.middle_open = float(l_of(lw)), bool(a <= l_mid < b)
    shape.is_ring, shape.reason = True, "ring"
    return shape
