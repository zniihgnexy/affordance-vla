import pytest

from affordance_vla.viz.r0_select import B_CAP, build_table, empty_cells, select


def pred(task, index, ok, err, event=0.01):
    plan = {"pred_to_true_m": err, "first_event_to_pred_m": event, "frame_match": {"base_body": True, "pixels": True}}
    return {"task": task, "index": index, "seed": 100 * index + len(task), "success": ok, "plan": plan}


def true(task, index, ok):
    return {"task": task, "index": index, "seed": 100 * index + len(task), "success": ok}


def table_of(spec):
    """spec: {task: [(map ok, true ok, error)] by index}"""
    p = [pred(t, i, ok, err) for t, rows in spec.items() for i, (ok, _, err) in enumerate(rows)]
    r = [true(t, i, ok) for t, rows in spec.items() for i, (_, ok, _) in enumerate(rows)]
    return build_table(p, r)


def test_groups_follow_the_rule_not_the_outcome():
    rows = [(False, False, 0.2)] * 4 + [
        (True, False, 0.01),
        (False, True, 0.2),
        (False, False, 0.2),
        (False, True, 0.2),
    ]
    picked = select(table_of({"OpenDrawer": rows}))
    assert [r["group"] for r in picked] == ["A", "A", "A", "A", "B", "B", "", "B"]
    assert [r["drawn"] for r in picked] == [True] * 6 + [False, True]


def test_an_episode_in_both_groups_is_marked_once():
    rows = [(False, True, 0.2)] + [(True, True, 0.01)] * 3
    picked = select(table_of({"OpenDrawer": rows}))
    assert [r["group"] for r in picked] == ["A+B", "A", "A", "A"]


def test_b_is_capped_per_task_by_index():
    rows = [(True, True, 0.01)] * 4 + [(False, True, 0.2)] * 12
    picked = select(table_of({"OpenCabinet": rows, "OpenDrawer": rows}))
    for task in ("OpenCabinet", "OpenDrawer"):
        b = [r["index"] for r in picked if r["task"] == task and "B" in r["group"]]
        assert b == list(range(4, 4 + B_CAP))


def test_states_exist_for_the_first_three_indices_only():
    picked = select(table_of({"OpenDrawer": [(True, True, 0.01)] * 5}))
    assert [r["has_states"] for r in picked] == [True, True, True, False, False]


def test_seed_mismatch_is_refused():
    with pytest.raises(ValueError, match="seeds differ"):
        build_table([pred("OpenDrawer", 0, True, 0.0)], [true("OpenDrawer", 0, True) | {"seed": 1}])


def test_empty_cells_named():
    notes = empty_cells(table_of({"CoffeeSetupMug": [(False, True, 0.2)] * 2, "OpenDrawer": [(True, True, 0.0)] * 2}))
    assert notes == [
        "CoffeeSetupMug: no success with the map plan (0/2)",
        "OpenDrawer: no failure with the map plan (2/2)",
    ]
