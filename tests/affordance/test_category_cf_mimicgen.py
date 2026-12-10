"""AFFO-63 (S4-1): the in-repo retargeting equals MimicGen's object-centric transform (cross-check, no installation).

MimicGen is not installed in the robocasa365 environment. Its source checkout (`$W/repos/mimicgen`, commit recorded in
`run_record.json`) is put on `sys.path`; only `mimicgen.utils.pose_utils` is imported (numpy only). Skipped when the
checkout is missing. The full MimicGen data generator is not used (needs `bs4` and a robosuite version that is not
in the environment, and installing packages is not allowed here).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from affordance_vla.affordance import category_cf as cf

WORK = os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla")
SRC = Path(os.environ.get("MIMICGEN_SRC", WORK + "/repos/mimicgen"))
pytestmark = pytest.mark.skipif(not (SRC / "mimicgen/utils/pose_utils.py").is_file(), reason="no MimicGen checkout")


def random_poses(rng, n):
    out = np.tile(np.eye(4), (n, 1, 1))
    out[:, :3, :3] = Rotation.random(n, random_state=int(rng.integers(1 << 30))).as_matrix()
    out[:, :3, 3] = rng.normal(size=(n, 3))
    return out


def test_retarget_matches_mimicgen_object_centric_transform():
    sys.path.insert(0, str(SRC))
    from mimicgen.utils.pose_utils import transform_source_data_segment_using_object_pose as mg

    rng = np.random.default_rng(3)
    eef, obj = random_poses(rng, 60), random_poses(rng, 60)
    event = 35
    grasp = cf.inv(obj[event]) @ eef[event]
    new_grasp = cf.rotate_about_axis(grasp, np.array([0, 0, 1.0]), np.zeros(3), np.radians(30))
    out = cf.retarget(eef, obj, event, new_grasp)
    w_new = obj[event] @ new_grasp
    for t in range(event, 60):  # after the contact: the new grasp rides with the object
        expect = mg(obj[t], w_new[None], obj[event])[0]
        assert np.allclose(out[t], expect, atol=1e-9)
    change = w_new @ cf.inv(eef[event])  # before the contact: the source segment moved with the changed grasp
    moved = mg(change @ obj[event], eef[:event], obj[event])
    assert np.allclose(moved, np.einsum("ij,tjk->tik", change, eef[:event]), atol=1e-9)
    assert np.allclose(out[event - 1], cf.blend_poses(eef[event - 1], moved[-1], cf.smoothstep(1 - 1 / cf.RAMP_STEPS)))
