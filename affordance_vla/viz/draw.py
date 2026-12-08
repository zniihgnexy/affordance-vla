"""Drawing the module's layers on a camera image with matplotlib: the heat of a score map, the 3D closing lines and
approach arrows of cells projected into the image, the contact depth, the decoded candidates and the truth.

Every function takes a `ViewMap` (a head's, or the labels') so a head and the truth are drawn by the same code.
"""

from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection

from affordance_vla.affordance.heads.predict import top_lines
from affordance_vla.affordance.lift import project
from affordance_vla.affordance.record import unit
from affordance_vla.affordance.schema import ViewMap
from affordance_vla.viz.style import INK, TRUTH


def show_image(ax, rgb: np.ndarray, dim: float = 0.0) -> None:
    img = rgb.astype(np.float32) / 255.0
    ax.imshow(img * (1 - dim) + dim * 0.5, extent=(0, rgb.shape[1], rgb.shape[0], 0), interpolation="bilinear")
    ax.set_xlim(0, rgb.shape[1])
    ax.set_ylim(rgb.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])


def heat(
    ax,
    a: np.ndarray,
    size: int,
    cmap: str = "viridis",
    vmin: float = 0.0,
    vmax: float = 1.0,
    alpha: float = 0.7,
    mask: np.ndarray | None = None,
):
    """A cell map laid over the image (pixel-sharp cells), cells where `mask` is False transparent."""
    a = np.ma.masked_array(a, mask=~mask if mask is not None else np.zeros(a.shape, bool))
    return ax.imshow(
        a, extent=(0, size, size, 0), cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha, interpolation="nearest"
    )


def cell_geometry(
    vm: ViewMap, thr: float, stride: int = 1, only: np.ndarray | None = None, topk: int | None = None
) -> dict[str, np.ndarray]:
    """For the cells of `vm` with score >= thr (every `stride`-th cell of a fine map; `only`: a bool mask of the cells
    allowed; `topk`: at most that many, the highest scores): pixel (u, v) of the contact, the
    base-frame contact point, closing line, approach direction and score. Needs dir3d, appr3d and a depth."""
    h, w = vm.shape
    rr, cc = np.mgrid[0:h:stride, 0:w:stride]
    rr, cc = rr.ravel(), cc.ravel()
    ok = (vm.score[rr, cc] >= thr) & (vm.inst[rr, cc] != -1)
    if only is not None:
        ok &= only[rr, cc]
    rr, cc = rr[ok], cc[ok]
    if topk is not None and len(rr) > topk:  # the strongest cells only: a head's score is high in many places
        best = np.argsort(-vm.score[rr, cc], kind="stable")[:topk]
        rr, cc = rr[best], cc[best]
    z = vm.cdepth[rr, cc] if vm.cdepth is not None else np.zeros(len(rr))
    z = np.where(z > 0, z, vm.depth[rr, cc])
    off = vm.offset[:, rr, cc] if vm.offset is not None else np.full((2, len(rr)), vm.patch / 2)
    u, v = cc * vm.patch + off[0], rr * vm.patch + off[1]
    K, cam = np.asarray(vm.camera.K, float), vm.camera
    cam_pts = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    p = cam_pts @ cam.R.T + cam.centre
    line = (
        top_lines(vm.dir3d[:, rr, cc].astype(np.float64)[:, :, None]).reshape(-1, 3) if vm.dir3d is not None else None
    )
    appr = None
    if vm.appr3d is not None:
        appr = vm.appr3d[:, rr, cc].T.astype(float)
        appr = appr / np.maximum(np.linalg.norm(appr, axis=1, keepdims=True), 1e-9)
    return {
        "uv": np.stack([u, v], -1),
        "p": p,
        "line": line,
        "appr": appr,
        "score": vm.score[rr, cc],
        "z": z,
        "rows": rr,
        "cols": cc,
    }


def draw_lines(ax, vm: ViewMap, g: dict, color: str, half_m: float = 0.035, lw: float = 1.6) -> None:
    """The cells' closing lines (undirected, +-half_m around the contact), projected with the camera."""
    segs = []
    for p, ln in zip(g["p"], g["line"]):
        uv, z = project(vm.camera, np.stack([p - half_m * ln, p + half_m * ln]))
        if np.isfinite(uv).all() and (z > 0).all():
            segs.append(uv)
    if segs:
        ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, capstyle="round"))


def draw_arrows(ax, vm: ViewMap, g: dict, color: str, length_m: float = 0.07) -> None:
    for p, a in zip(g["p"], g["appr"]):
        uv, z = project(vm.camera, np.stack([p, p + length_m * unit(a)]))
        if np.isfinite(uv).all() and (z > 0).all():
            ax.annotate(
                "",
                xy=tuple(uv[1]),
                xytext=tuple(uv[0]),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 1.1,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 7,
                },
            )


def draw_candidate(
    ax,
    camera,
    point,
    closing,
    approach,
    color: str,
    label: str = "",
    half_m: float = 0.04,
    marker_size: float = 34,
    ring: bool = True,
) -> None:
    """A record's contact (dot), closing line (segment) and approach (arrow), as the module's overlays draw them."""
    point = np.asarray(point, float)
    uv, z = project(camera, point)
    if not (np.isfinite(uv).all() and z[0] > 0):
        return
    for d, arrow in ((np.asarray(closing, float), False), (np.asarray(approach, float), True)):
        a, b = (point - half_m * d, point + half_m * d) if not arrow else (point, point + 2 * half_m * d)
        q, zz = project(camera, np.stack([a, b]))
        if np.isfinite(q).all() and (zz > 0).all():
            if arrow:
                ax.annotate(
                    "",
                    xy=tuple(q[1]),
                    xytext=tuple(q[0]),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": color,
                        "lw": 1.2,
                        "shrinkA": 0,
                        "shrinkB": 0,
                        "mutation_scale": 8,
                    },
                )
            else:
                ax.plot(q[:, 0], q[:, 1], color=color, lw=2.2, solid_capstyle="round")
    ax.scatter(
        uv[0, 0], uv[0, 1], s=marker_size, c=color, edgecolors="white" if ring else color, linewidths=1.0, zorder=5
    )
    if label:
        ax.text(
            uv[0, 0] + 5,
            uv[0, 1] - 5,
            label,
            color=color,
            fontsize=7.5,
            fontweight="bold",
            zorder=6,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.65},
        )


def draw_truth(ax, camera, frame, with_templates: bool = False, color: str = TRUTH) -> None:
    g = frame.demo_grasp
    draw_candidate(ax, camera, g.point, g.closing, g.approach, color)
    if with_templates:
        for t in frame.targets:
            if t["source"] != "demo":
                tg = t["record"].grasps[0]
                draw_candidate(ax, camera, tg.point, tg.closing, tg.approach, "#c9a227", marker_size=18)


def title_strip(ax, text: str, color: str = INK, size: float = 8.5, **kw) -> None:
    ax.set_title(text, color=color, fontsize=size, loc="left", pad=3, **kw)
