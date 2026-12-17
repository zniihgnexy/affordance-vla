"""Putting another object into a demonstration's scene file (AFFO-63 round 3): xml only."""

import xml.etree.ElementTree as ET

import pytest

from affordance_vla.sim import rc365_cf_xml as x

SOURCE = """<mujoco><compiler inertiagrouprange="0 0"/>
<asset>
  <mesh name="m_old" file="old.obj"/><mesh name="m_shared" file="shared.obj"/>
  <texture name="t_old" file="t.png"/>
  <material name="mat_old" texture="t_old"/><material name="mat_shared"/>
</asset>
<worldbody>
  <body name="machine" pos="1 2 3"><geom mesh="m_shared" material="mat_shared"/></body>
  <body name="obj_main" pos="0 0 1"><joint name="obj_joint0" type="free"/>
    <geom mesh="m_old" material="mat_old"/><geom mesh="m_shared"/></body>
</worldbody></mujoco>"""

NEW = """<mujoco><compiler/>
<asset>
  <mesh name="m_new" file="new.obj"/><mesh name="m_shared" file="shared.obj"/>
  <texture name="t_new" file="tn.png"/>
  <material name="mat_new" texture="t_new"/>
</asset>
<worldbody>
  <body name="machine" pos="9 9 9"><geom mesh="m_shared"/></body>
  <body name="obj_main" pos="0 0 2"><joint name="obj_joint0" type="free"/>
    <geom mesh="m_new" material="mat_new"/><geom mesh="m_shared"/></body>
</worldbody></mujoco>"""


def names(root, tag):
    return {e.get("name") for e in root.iter(tag)}


def test_only_the_swapped_body_and_its_own_assets_are_replaced():
    out = ET.fromstring(x.transplant(SOURCE, NEW, ["obj_main"]))
    assert names(out, "mesh") == {"m_new", "m_shared"}  # the old mug's mesh is gone, the shared one stays
    assert names(out, "material") == {"mat_new", "mat_shared"}
    assert names(out, "texture") == {"t_new"}
    obj = next(b for b in out.iter("body") if b.get("name") == "obj_main")
    assert [g.get("mesh") for g in obj.findall("geom")] == ["m_new", "m_shared"]
    assert obj.find("joint").get("name") == "obj_joint0"


def test_everything_else_stays_the_demonstrations():
    out = ET.fromstring(x.transplant(SOURCE, NEW, ["obj_main"]))
    assert out.find("compiler").get("inertiagrouprange") == "0 0"  # the source's compiler attributes
    machine = next(b for b in out.iter("body") if b.get("name") == "machine")
    assert machine.get("pos") == "1 2 3"  # the appliance is not moved to where the rebuilt scene put it


def test_the_body_keeps_its_place_in_the_tree():
    out = ET.fromstring(x.transplant(SOURCE, NEW, ["obj_main"]))
    assert [b.get("name") for b in out.find("worldbody")] == ["machine", "obj_main"]


def test_a_body_missing_from_a_scene_is_an_error():
    with pytest.raises(KeyError):
        x.transplant(SOURCE, NEW, ["nope"])


def test_handle_bodies_are_the_bodies_with_a_cabinet_handle_mesh():
    xml = (
        '<mujoco><worldbody><body name="door"><body name="h1"><geom mesh="a_CabinetHandle036_vis"/></body>'
        '<geom mesh="plain"/></body><body name="h2"><geom mesh="CabinetHandle5"/></body></worldbody></mujoco>'
    )
    assert x.handle_bodies(xml) == ["h1", "h2"]
