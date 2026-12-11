"""Data of the running example of the review of 7 - 13 Dec 2026: `M_tall_thin` episode 0 (seed 1576144014).

Everything is read from `report/media/weekly_2026_12_07/example_000/`, the files copied read-only from the server's NAS
(`runs/rc365_category/s5_bench_v1/frames/M_tall_thin_000.npz`, the truth file, and the prediction files of S5-2 and S5-3; the paths
are in `SOURCES`). All geometry is in the robot base frame, metres. Nothing here is a new experiment: `truth_map` repaints the
truth label with the code of the S5-2 round trip (`affordance_vla/affordance/labels.py`, `decode.py`) and `check_roundtrip`
compares it with the stored prediction file.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "report/media/weekly_2026_12_07/example_000"
FIGS = EX / "figs"
NAS = "/mnt/nas/xinyizheng/affordance_vla/runs/rc365_category"
SOURCES = {
    "frame": f"{NAS}/s5_bench_v1/frames/M_tall_thin_000.npz (benchmark aa026a8)",
    "truth": f"{NAS}/s5_bench_v1/truth/M_tall_thin_000.json",
    "S3-2 head": f"{NAS}/s5_2_reg_v1/preds/s32/M_tall_thin_000.json",
    "B-geo": f"{NAS}/s5_2_reg_v1/preds/b_geo/M_tall_thin_000.json",
    "round trip": f"{NAS}/s5_2_reg_v1/preds/roundtrip/M_tall_thin_000.json",
    "route A": f"{NAS}/s5_3_point_v1/{{preds,outputs}}/pointmap_main/M_tall_thin_000.{{json,npz}}",
}
INSTRUCTION = "Pick the mug from the counter and place it under the coffee machine dispenser."
SEED = 1576144014


@lru_cache(maxsize=1)
def frame() -> dict:
    z = np.load(EX / "frame_M_tall_thin_000.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def truth_point() -> np.ndarray:
    return np.asarray(frame()["gt_contact_base"], float)


def pred(name: str) -> dict:
    return json.loads((EX / "preds" / f"{name}.json").read_text())


def s32_candidates() -> tuple[np.ndarray, np.ndarray, int]:
    """Points, confidences and the chosen index of the S3-2 head's decoded candidates on this frame."""
    info = pred("s32")["info"]
    pts = np.asarray([c["point"] for c in info["candidates"]], float)
    return pts, np.asarray([c["confidence"] for c in info["candidates"]], float), int(info["chosen"])


def pred_point(name: str) -> np.ndarray | None:
    """The selected contact point of a prediction file (for the S3-2 head: its chosen candidate, not the first)."""
    if name == "s32":
        pts, _, chosen = s32_candidates()
        return pts[chosen]
    rec = pred(name).get("record")
    return np.asarray(rec["grasps"][0]["point"], float) if rec else None


def route_a() -> dict:
    """Route A's raw per-point outputs on this frame: base-frame points, probability (sigmoid of the score), instruction score."""
    z = np.load(EX / "pointmap" / "main_out.npz")
    keep = ~z["pad"]
    sig = lambda a: 1 / (1 + np.exp(-a.astype(np.float64)))  # noqa: E731
    return {
        "xyz": z["xyz"][keep].astype(float),
        "prob": sig(z["score"][keep]),
        "sel": sig(z["sel"][keep]),
        "view": z["view"][keep],
    }


def err_cm(point: np.ndarray | None) -> float | None:
    return None if point is None else 100 * float(np.linalg.norm(point - truth_point()))


def lift_view(view: int, mask: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Base-frame points and colours of one depth view (all valid pixels, or only the target mug's)."""
    f = frame()
    depth = f["depth"][view].astype(np.float64)
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    K, T = np.asarray(f["K"][view], float), np.asarray(f["T"][view], float)
    z = depth
    cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], axis=-1)
    pts = cam @ T[:3, :3].T + T[:3, 3]
    ok = depth > 0
    if mask:
        ok &= f["target_mask"][view]
    return pts[ok], f["rgb"][view][ok]


def project(view: int, points: np.ndarray) -> np.ndarray:
    """Pixel coordinates (u, v) in a 224 x 224 view of base-frame points, shape (N, 2); NaN behind the camera."""
    f = frame()
    K, T = np.asarray(f["K"][view], float), np.asarray(f["T"][view], float)
    cam = (np.atleast_2d(points) - T[:3, 3]) @ T[:3, :3]
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([K[0, 0] * cam[:, 0] / z + K[0, 2], K[1, 1] * cam[:, 1] / z + K[1, 2]], axis=-1)
    uv[z <= 0] = np.nan
    return uv


def mug_centre() -> np.ndarray:
    """Middle of the mug body: the category frame's origin (base of the body) lifted by half the body height."""
    f = frame()
    height = json.loads(str(f["shape"]))["height_m"]
    return np.asarray(f["frame_origin_base"], float) + np.array([0.0, 0.0, height / 2])


@lru_cache(maxsize=1)
def truth_map():
    """The truth label painted on both views (16 px cells + offset + 3D layers + contact depth) and its decoded top candidate."""
    from affordance_vla.affordance.decode import DecodeConfig, decode_maps
    from affordance_vla.affordance.labels import Target, paint_view, patchify
    from affordance_vla.affordance.record import Record
    from affordance_vla.affordance.schema import BACKGROUND, Camera

    f = frame()
    truth = Record.from_dict(json.loads(str(f["truth_record"])))
    g = truth.grasp(truth.selected)
    target = Target(
        1, truth.part.role, np.asarray(g.point), np.asarray(g.closing), np.asarray(g.approach), 0.02, "roundtrip"
    )
    views = []
    for v in range(len(f["depth"])):
        cam = Camera(f"view{v}", f["K"][v], f["T"][v], f["depth"][v].shape)
        inst = np.where(f["target_mask"][v], 1, BACKGROUND).astype(np.int32)
        views.append(patchify(paint_view(cam, f["depth"][v], inst, [target], True, "ray", True, True), 16, True))
    cands = decode_maps(views, DecodeConfig.for_patch(16, use_3d_layers=True, use_contact_depth=True))
    return views, cands


def check_roundtrip() -> float:
    """Distance (cm) between the point repainted here and the stored round-trip prediction; ~0 when the code is the same."""
    _, cands = truth_map()
    return 100 * float(np.linalg.norm(cands[0].point - pred_point("roundtrip")))


def map_cells(views, min_score: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """16 x 16 map cells with score > min_score as base-frame points (cell + offset, lifted with the contact depth)."""
    f = frame()
    pts, score = [], []
    for v, vm in enumerate(views):
        ii, jj = np.nonzero(vm.score > min_score)
        u = (jj * 16 + vm.offset[0, ii, jj]) if vm.offset is not None else (jj + 0.5) * 16
        w = (ii * 16 + vm.offset[1, ii, jj]) if vm.offset is not None else (ii + 0.5) * 16
        z = vm.cdepth[ii, jj]
        K, T = np.asarray(f["K"][v], float), np.asarray(f["T"][v], float)
        cam = np.stack([(u - K[0, 2]) / K[0, 0] * z, (w - K[1, 2]) / K[1, 1] * z, z], axis=-1)
        pts.append(cam @ T[:3, :3].T + T[:3, 3])
        score.append(vm.score[ii, jj])
    return np.concatenate(pts), np.concatenate(score)
