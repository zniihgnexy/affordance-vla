"""Object families of the interaction descriptor (AFFO-36): groups, stored-event lists, object-frame labels."""

import json

import numpy as np

from affordance_vla.plan import rc365_interaction_io as io
from affordance_vla.plan import rc365_interaction_labels as lab
from affordance_vla.plan import rc365_object_groups as og
from affordance_vla.sim.rc365_episodes import instance_key


def _ellipsoid(a, b, c, n=4000, seed=0):
    p = np.random.default_rng(seed).normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True) * np.array([a, b, c])


def test_instance_key_accepts_the_upright_model_file():
    base = "/root/robocasa/models/assets/objects/lightwheel/sandwich_bread/SandwichBread007"
    assert instance_key(f"{base}/model_upright.xml") == "lightwheel/sandwich_bread/SandwichBread007"
    assert instance_key(f"{base}/model.xml") == "lightwheel/sandwich_bread/SandwichBread007"


def test_spreads_are_sorted_principal_standard_deviations():
    s = og.spreads(_ellipsoid(0.10, 0.04, 0.01))
    assert s[0] > s[1] > s[2] and s[0] / s[1] > 2


def test_shape_groups_follow_the_thresholds_and_skip_the_mug():
    spreads = {
        "a/tongs/1": og.spreads(_ellipsoid(0.15, 0.02, 0.02)),
        "a/slice/1": og.spreads(_ellipsoid(0.05, 0.05, 0.01)),
        "a/lime/1": og.spreads(_ellipsoid(0.02, 0.02, 0.02)),
        "a/melon/1": og.spreads(_ellipsoid(0.08, 0.08, 0.08)),
        "a/mug/1": og.spreads(_ellipsoid(0.05, 0.05, 0.05)),
    }
    cats = {k: k.split("/")[1] for k in spreads}
    groups = og.shape_groups(og.category_shapes(spreads, cats), 0.5, 0.5, 0.04)
    assert groups == {"tongs": "elongated", "slice": "flat", "lime": "compact_small", "melon": "compact_large"}


def test_category_groups_keep_categories_with_enough_pretrain_events_only():
    events = [{"category": "apple", "split": "pretrain"}] * 3 + [{"category": "fig", "split": "pretrain"}]
    events += [{"category": "fig", "split": "target"}] * 5 + [{"category": "mug", "split": "pretrain"}] * 9
    assert og.category_groups(events, 3) == {"apple": "apple", "fig": "other"}


def test_action_type_uses_the_group_of_another_objects_category_and_keeps_the_old_default():
    meta = {"kind": "object", "category": "apple"}
    assert io.action_type(meta) == "other_object"
    assert io.action_type(meta, groups={"apple": "round"}) == "round"
    assert io.action_type(meta, groups={}) == "other_object"
    assert io.action_type({"kind": "object", "category": "mug"}, True, {"mug": "x"}) == "mug_handle"


def _store_event(folder, name, kind):
    io.save_event(folder / "events" / f"{name}.npz", {"x": np.zeros(1)}, {"kind": kind, "name": name})


def test_list_events_reads_several_runs_skips_repeated_names_and_filters_kinds(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _store_event(a, "e1", "object")
    _store_event(a, "e2", "part")
    _store_event(b, "e1", "object")
    _store_event(b, "e3", "object")
    names = [e.name for e in io.list_events([a, b])]
    assert names == ["e1", "e2", "e3"]
    assert [e.name for e in io.list_events([a, b], ["object"])] == ["e1", "e3"]
    assert [e.name for e in io.list_events(a)] == ["e1", "e2"]


def test_object_frame_labels_are_set_for_another_object_only_when_asked():
    steps = np.arange(-20, 41)  # t0 = 0
    arrays = {
        "track_step": steps,
        "track_rot": np.tile(np.eye(3), (len(steps), 1, 1)),
        "track_target_rot": np.tile(np.eye(3), (len(steps), 1, 1)),
        "track_centre": np.stack([np.zeros(len(steps)), np.zeros(len(steps)), 0.005 * np.maximum(steps, 0)], axis=1),
        "track_target_pos": np.zeros((len(steps), 3)),
    }
    meta = {"kind": "object", "category": "apple", "instance": "a/apple/1", "split": "pretrain", "kitchen": "k"}
    meta["step"] = 0
    event = io.Event("e", meta, None)
    old = lab.label_event(event, arrays, {}, {"apple": "round"})
    assert old.closing is None and old.motion is None and old.action == "round"
    new = lab.label_event(event, arrays, {}, {"apple": "round"}, object_frame=True)
    assert np.allclose(new.closing, [1, 0, 0]) and np.allclose(new.motion, [0, 0, 1])


def test_groups_file_round_trips_as_the_check_reads_it(tmp_path):
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"groups": {"apple": "round"}}))
    assert json.loads(path.read_text())["groups"] == {"apple": "round"}
