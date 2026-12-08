"""The interaction record: fields, undirected closing line, JSON round trip (AFFO-45, moved by AFFO-52)."""

import json

import numpy as np
import pytest

from affordance_vla.affordance import record as rec


def make_record(**over) -> rec.Record:
    grasps = [
        rec.Grasp(
            "g1",
            "bar_mid",
            [0, -0.025, 0],
            [0, 1, 0],
            [1, 0, 0],
            0.07,
            0.03,
            {"pos": [0, -0.01, 0], "rot": np.eye(3).tolist()},
            {"source": "geometry", "measured": None},
        ),
        rec.Grasp("g2", "near_post", [0, -0.025, 0.04], [0, 1, 0], [-1, 0, 0], 0.07, 0.03),
    ]
    motion = rec.Motion("slide", "slidejoint", [0, 1, 0], [0, 0, 0], -1.0, -0.0001, -0.582, [-0.6, 0.0], 0.95, 0.97)
    feas = [
        rec.Feasibility(
            "g1",
            0.0,
            0.032,
            0.0,
            "finger2",
            "door_g2",
            [[0.0, 1.0]],
            True,
            None,
            0.03,
            {"progress": [0.0, 1.0], "clearance": [[0.04, 0.03, 0.05]] * 2},
        )
    ]
    kwargs = dict(
        part=rec.Part("handle_main", "drawer_handle", "door_main", model="CabinetHandle050"),
        grasps=grasps,
        motion=motion,
        feasibility=feas,
        selected="g1",
        meta={"episode": 0},
    )
    kwargs.update(over)
    return rec.Record(**kwargs)


def test_json_round_trip_keeps_every_field(tmp_path):
    record = make_record()
    rec.save(record, tmp_path / "r.json")
    back = rec.load(tmp_path / "r.json")
    assert back == record
    assert json.loads((tmp_path / "r.json").read_text())["schema"] == rec.SCHEMA
    assert {"part", "grasps", "motion", "feasibility", "selected", "version"} <= set(record.to_dict())


def test_the_closing_line_has_no_direction():
    a = make_record().grasp("g1").closing
    b = make_record().grasp("g2").closing  # given as [-1, 0, 0]
    assert a == b == [1.0, 0.0, 0.0]
    assert rec.line_angle_deg([0, 0, 1], [0, 0, -1]) == pytest.approx(0.0)
    assert rec.line_angle_deg([1, 0, 0], [0, 1, 0]) == pytest.approx(90.0)


def test_a_closing_line_must_be_perpendicular_to_the_approach_direction():
    with pytest.raises(ValueError, match="perpendicular"):
        rec.Grasp("g", "k", [0, 0, 0], [0, 1, 0], [0, 1, 0], 0.07, 0.03)


def test_editing_g_star_bumps_the_version_and_checks_the_id():
    record = make_record()
    edited = record.with_selected("g2")
    assert (edited.selected, edited.version, record.selected, record.version) == ("g2", 2, "g1", 1)
    with pytest.raises(ValueError, match="selected"):
        record.with_selected("g9")


def test_motion_travel_follows_the_opening_direction():
    motion = make_record().motion
    assert motion.travel == pytest.approx(0.5819, abs=1e-4)  # opening = q going down by 0.582
    assert motion.open_direction == [-0.0, -1.0, -0.0] or motion.open_direction == [0.0, -1.0, 0.0]


def test_unknown_fields_and_schemas_are_refused():
    d = make_record().to_dict()
    d["grasps"][0]["colour"] = "red"
    with pytest.raises(ValueError, match="unknown fields"):
        rec.Record.from_dict(d)
    with pytest.raises(ValueError, match="schema"):
        rec.Record.from_dict({**make_record().to_dict(), "schema": "other/v9"})


def test_duplicate_grasp_ids_and_bad_sources_are_refused():
    record = make_record()
    with pytest.raises(ValueError, match="unique"):
        make_record(grasps=[record.grasps[0], record.grasps[0]])
    with pytest.raises(ValueError, match="source"):
        make_record(part=rec.Part("h", "drawer_handle", "d", source="guess"))
