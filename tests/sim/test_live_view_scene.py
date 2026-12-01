import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from affordance_vla.sim.live_view import Line, Marker, add_to_scene  # noqa: E402

XML = "<mujoco><worldbody><geom type='plane' size='1 1 0.1'/></worldbody></mujoco>"


def _scene(maxgeom=20):
    model = mujoco.MjModel.from_xml_string(XML)
    return mujoco.MjvScene(model, maxgeom=maxgeom)


def test_markers_and_lines_become_geoms_and_an_arrow_adds_a_head():
    scene = _scene()
    lines = (Line(np.zeros(3), np.ones(3)), Line(np.zeros(3), np.ones(3), arrow=True))
    add_to_scene(scene, (Marker(np.zeros(3)),), lines)
    assert scene.ngeom == 1 + 1 + 2


def test_geoms_past_the_scene_capacity_are_dropped_not_an_error():
    scene = _scene(maxgeom=2)
    add_to_scene(scene, tuple(Marker(np.zeros(3)) for _ in range(5)), (Line(np.zeros(3), np.ones(3)),))
    assert scene.ngeom == 2
