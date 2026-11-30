"""The simulator-facing parts of the interaction descriptor on a tiny MuJoCo model (AFFO-32); skipped without
mujoco (it is in the robocasa365 env, not in the Mac test env)."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from affordance_vla.sim import rc365_sphere as sph  # noqa: E402
from affordance_vla.sim import scene_points as sp  # noqa: E402

XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" contype="0" conaffinity="0"/>
    <body name="crate" pos="0.5 0 0.1">
      <geom name="crate_box" type="box" size="0.1 0.1 0.1" contype="0" conaffinity="0"/>
      <body name="lid" pos="0 0 0.12">
        <joint name="lid_hinge" type="hinge" axis="1 0 0"/>
        <joint name="lid_slide" type="slide" axis="0 0 1"/>
        <geom name="lid_box" type="box" size="0.05 0.05 0.02" contype="0" conaffinity="0"/>
        <body name="knob" pos="0 0 0.03">
          <joint name="handle_joint" type="hinge" axis="0 0 1"/>
          <geom name="knob_cyl" type="cylinder" size="0.01 0.02" contype="0" conaffinity="0"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture()
def model_data():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_subtree_holds_the_body_and_everything_below_it(model_data):
    model, _ = model_data
    lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "lid")
    names = {model.body(b).name for b in sph.subtree(model, lid)}
    assert names == {"lid", "knob"}


def test_part_joint_prefers_the_handle_joint_and_otherwise_the_first_hinge_or_slide(model_data):
    model, _ = model_data
    body = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    assert model.joint(sph.part_joint(model, body("knob"))).name == "handle_joint"
    assert model.joint(sph.part_joint(model, body("lid"))).name == "lid_hinge"  # first of two on the body


def test_scene_surface_samples_only_inside_the_ball_with_the_right_geom_ids(model_data):
    model, data = model_data
    geoms = np.arange(model.ngeom)
    surface = sp.SceneSurface(model, geoms)
    centre = np.array([0.5, 0.0, 0.3])  # on the top of the crate lid region
    points, normals, ids = surface.sample(data, centre, 0.1, 40000, seed=0)
    assert len(points) > 100 and len(points) == len(normals) == len(ids)
    assert (np.linalg.norm(points - centre, axis=1) <= 0.1 + 1e-9).all()
    names = {model.geom(int(g)).name for g in set(ids)}

    assert "lid_box" in names and "floor" not in names
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)


def test_a_sampled_box_face_lies_on_the_box_surface(model_data):
    model, data = model_data
    box = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "lid_box")
    points, _, ids = sp.SceneSurface(model, np.array([box])).sample(data, data.geom_xpos[box], 0.2, 40000, seed=1)
    local = (points - data.geom_xpos[box]) @ data.geom_xmat[box].reshape(3, 3)
    half = model.geom_size[box]
    assert (np.abs(local) <= half + 1e-6).all()
    assert (np.isclose(np.abs(local), half, atol=1e-6).any(axis=1)).all()  # every point is on a face
