"""Why a B-geo frame is not a hit (AFFO-71, S5-2): one label per frame, from the registration against the truth frame.

The truth frame (`frame_origin_base`, `frame_axes_base`) is a check only. Order of the rules (fixed before the
benchmark was scored, numbers below): no answer first, then where the registered body is, then how it is turned, then
what is read on the handle.
"""

from __future__ import annotations

import numpy as np

CLUSTER_CM = 4.0  # fitted axis further than this from the true one: another object (or a merged cluster)
FIT_CM = 1.5  # fitted axis further than this: the body fit is off
AZIMUTH_DEG = 25.0  # handle direction further than this from the true one
TYPES = (
    "hit",
    "no cluster fits a mug (no_target)",
    "handle not visible",
    "wrong cluster",
    "body fit off",
    "handle azimuth off",
    "read on the handle off",
)


def failure_type(status: str, cls: str, truth_origin, truth_x, centre_xy=None, azimuth=None) -> str:
    if cls == "hit":
        return TYPES[0]
    if status == "no_target":
        return TYPES[1]
    if status == "handle_not_visible":
        return TYPES[2]
    err_cm = 100 * float(np.linalg.norm(np.asarray(centre_xy) - np.asarray(truth_origin)[:2]))
    if err_cm > CLUSTER_CM:
        return TYPES[3]
    if err_cm > FIT_CM:
        return TYPES[4]
    t = np.asarray(truth_x, float)[:2]
    t = t / np.linalg.norm(t)
    az = np.degrees(np.arccos(np.clip(t @ np.array([np.cos(azimuth), np.sin(azimuth)]), -1, 1)))
    return TYPES[5] if az > AZIMUTH_DEG else TYPES[6]
