"""AFFO-62: the pure parts of the demonstration-replay feasibility check."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from affordance_vla.sim import rc365_feasibility as rf
from affordance_vla.sim import rc365_variants as rv

DEMO = """<mujoco><asset><mesh name="robot0_m" file="old"/><mesh name="table_m" file="t"/></asset>
<worldbody><body name="robot0_base" pos="1 1 1"/><body name="left_eef_target"/><body name="right_eef_target"/>
<body name="coffee_main" pos="4 0 1"/></worldbody><actuator><motor name="robot0_torq_j1"/></actuator>
<sensor/><tendon/><equality/><contact/></mujoco>"""
SCENE = """<mujoco><asset><mesh name="robot0_m" file="new"/><mesh name="table_m" file="t"/></asset>
<worldbody><body name="robot0_base" pos="9 9 9"/><body name="left_eef_target"/><body name="right_eef_target"/>
<body name="coffee_main" pos="3.5 0.5 1" quat="1 0 0 0"/></worldbody><actuator><motor name="x"/></actuator>
<sensor/><tendon/><equality/><contact/></mujoco>"""


def test_with_demo_robot_takes_robot_and_fixture_poses_from_the_demonstration() -> None:
    root = ET.fromstring(rf.with_demo_robot(SCENE, DEMO))
    bodies = {b.get("name"): b for b in root.find("worldbody")}
    assert bodies["robot0_base"].get("pos") == "1 1 1"
    assert bodies["coffee_main"].get("pos") == "4 0 1" and bodies["coffee_main"].get("quat") is None
    meshes = {m.get("name"): m.get("file") for m in root.find("asset")}
    assert meshes == {"robot0_m": "old", "table_m": "t"}
    assert [m.get("name") for m in root.find("actuator")] == ["robot0_torq_j1"]


def test_varied_meta_swaps_object_scale_and_handle_without_touching_the_original(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(rv, "_instance_path", lambda category, key: f"/assets/{key}/model.xml")
    meta = {"style_id": 12, "object_cfgs": [{"name": "obj", "info": {"mjcf_path": "/old/model.xml"}},
                                            {"name": "other", "info": {"mjcf_path": "/x/model.xml"}}]}
    variant = rv.Variant("long", "M", "CoffeeSetupMug", "mug", instance="objaverse/mug/mug_8", object_scale=(1, 1, 2))
    out = rf.varied_meta(meta, variant, 0, tmp_path)
    assert out["object_cfgs"][0]["info"]["mjcf_path"] == "/assets/objaverse/mug/mug_8/model.xml"
    assert out["object_cfgs"][0]["object_scale"] == [1, 1, 2]
    assert out["object_cfgs"][1]["info"]["mjcf_path"] == "/x/model.xml"
    assert meta["object_cfgs"][0]["info"]["mjcf_path"] == "/old/model.xml"
    assert "object_scale" not in meta["object_cfgs"][0]
    plain = rf.varied_meta(meta, rv.Variant("seen", "M", "CoffeeSetupMug", "mug"), 0, tmp_path)
    assert plain == meta


def test_varied_meta_puts_the_style_handle_in(tmp_path) -> None:
    folder = tmp_path / "models/assets/scenes/kitchen_styles/train"
    folder.mkdir(parents=True)
    (folder / "style012.yaml").write_text("cabinet:\n  default: [gentex027, CabinetHandle026]\n")
    meta = {"style_id": 12, "object_cfgs": []}
    variant = rv.Variant("h", "D", "OpenDrawer", None, handles=("CabinetHandle001",))
    out = rf.varied_meta(meta, variant, 3, tmp_path)
    assert out["style_id"]["cabinet"]["default"] == ["gentex027", "CabinetHandle001"]
