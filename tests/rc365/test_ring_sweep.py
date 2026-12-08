"""The interaction-sphere sweep on an artificial scene with known clearances (AFFO-45).

Scene: a wall whose near face is at y = 0.29; a drawer body that slides along +y (joint `slide`) holding a handle body
(the target) and a panel geom behind it (moves with the drawer); a free box (an object: never an obstacle); and a
proxy of three boxes: the palm at the grasp frame's origin, a finger 0.1 m to each side. The frame is fixed in the
handle, so the proxy moves with the drawer.
"""

import numpy as np
import pytest

from affordance_vla.sim import ring_sweep as rs

mujoco = pytest.importorskip("mujoco")

XML = """
<mujoco>
  <worldbody>
    <geom name="wall" type="box" size="0.5 0.01 0.5" pos="0 0.30 0" contype="1" conaffinity="1"/>
    <body name="drawer" pos="0 0 0">
      <joint name="slide" type="slide" axis="0 1 0" range="0 0.4"/>
      <geom name="moving_panel" type="box" size="0.2 0.005 0.2" pos="0 -0.05 0" contype="1" conaffinity="1"/>
      <body name="handle" pos="0 0 0">
        <geom name="handle_bar" type="box" size="0.01 0.01 0.01" contype="1" conaffinity="1"/>
      </body>
    </body>
    <body name="proxy_holder" pos="2 2 2">
      <geom name="palm" type="box" size="0.02 0.02 0.02" contype="0" conaffinity="0"/>
      <geom name="f1" type="box" size="0.005 0.005 0.005" contype="0" conaffinity="0"/>
      <geom name="f2" type="box" size="0.005 0.005 0.005" contype="0" conaffinity="0"/>
    </body>
    <body name="box_obj" pos="0 0.1 0"><freejoint/>
      <geom name="free_box" type="box" size="0.05 0.05 0.05" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
</mujoco>
"""
FRAME = (np.zeros(3), np.eye(3))


class FakeProxy:
    def __init__(self, model):
        self.geoms = np.array([model.geom(n).id for n in ("f1", "f2", "palm")])
        self.part = np.array([0, 1, 2])
        self.pos = np.array([[-0.1, 0, 0], [0.1, 0, 0], [0, 0, 0]], dtype=float)
        self.rot = np.tile(np.eye(3), (3, 1, 1))
        self.reach = 0.2

    def place(self, data, origin, rot):
        data.geom_xpos[self.geoms] = origin + self.pos @ rot.T
        data.geom_xmat[self.geoms] = np.einsum("ij,njk->nik", rot, self.rot).reshape(-1, 9)


@pytest.fixture()
def scene():
    model = mujoco.MjModel.from_xml_string(XML)
    handle = model.body("handle").id
    return model, FakeProxy(model), handle, rs.obstacle_geoms(model, handle)


def run(scene, q_end, step=0.01):
    model, proxy, handle, others = scene
    return rs.sweep(model, np.zeros(model.nq), 0, rs.q_steps(0.0, q_end, step), handle, proxy, FRAME, others)


def test_obstacles_leave_out_the_target_and_free_objects(scene):
    model, _, _, others = scene
    assert {model.geom(int(g)).name for g in others} == {"wall", "moving_panel"}


def test_clearance_along_the_travel_matches_the_known_gap(scene):
    result = run(scene, 0.25)
    q = result.q
    # the wall's near face is at y = 0.29; the palm's far face is at y = q + 0.02, a finger's at q + 0.005
    # (the panel that moves with the drawer is nearer, 0.025 m, so the wall's gap is read from `static`)
    assert np.allclose(result.static[:, 2], np.minimum(0.29 - (q + 0.02), rs.CAP_M), atol=1e-6)
    assert np.allclose(result.static[:, 0], np.minimum(0.29 - (q + 0.005), rs.CAP_M), atol=1e-6)
    assert result.progress[0] == 0 and result.progress[-1] == 1


def test_static_clearance_leaves_out_what_moves_with_the_part(scene):
    model, _, _, _ = scene
    result = run(scene, 0.25)
    # the moving panel is 0.045 m behind the palm's near face (y = -0.05 + 0.005 .. against -0.02): a constant gap of
    # 0.025 m, smaller than the wall's gap until the wall comes within 0.025 m; the static value ignores the panel
    wall = np.minimum(0.29 - (result.q + 0.02), rs.CAP_M)
    assert np.allclose(result.clearance[:, 2], np.minimum(0.025, wall), atol=1e-6)
    assert np.allclose(result.static[:, 2], np.minimum(0.29 - (result.q + 0.02), rs.CAP_M), atol=1e-6)
    assert model.geom(int(result.blocker[0, 2])).name == "moving_panel"
    assert model.geom(int(result.static_blocker[-1, 2])).name == "wall"


def test_summary_reports_minimum_interval_and_blocker(scene):
    model, *_ = scene
    result = run(scene, 0.25, step=0.005)
    name = lambda g: model.geom(g).name  # noqa: E731
    out = rs.summarise(result, threshold=0.03, geom_name=name, static=True)
    assert out["min_clearance"] == pytest.approx(0.02, abs=1e-6)  # 0.29 - 0.25 - 0.02, at the end of the travel
    assert out["min_at_progress"] == pytest.approx(1.0)
    assert (out["min_part"], out["min_blocker"]) == ("palm", "wall")
    assert out["complete"] is False
    ((start, end),) = out["feasible"]
    assert start == 0.0 and end == pytest.approx(0.96, abs=1e-6)  # 0.27 - 0.25 p = 0.03
    assert out["first_blocked"] == pytest.approx(0.96, abs=0.01)


def test_a_clear_travel_is_complete(scene):
    model, *_ = scene
    result = run(scene, 0.2)
    out = rs.summarise(result, threshold=0.0, geom_name=lambda g: model.geom(g).name, static=True)
    assert out["complete"] and out["feasible"] == [[0.0, 1.0]] and out["first_blocked"] is None


def test_feasible_intervals_split_where_the_clearance_dips():
    progress = np.linspace(0, 1, 5)
    clearance = np.array([0.02, -0.02, -0.02, 0.02, 0.02])
    assert rs.feasible_intervals(progress, clearance, 0.0) == [[0.0, 0.125], [0.625, 1.0]]
