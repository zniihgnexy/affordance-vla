"""Tables of the AFFO-20 evaluation (rc365_plan_eval)."""
from affordance_vla.analysis.rc365_plan_eval import compare, follow_cells, success_outcomes, success_rates


def row(task, index, given, reached_true, reached_moved, success=False, is_target=None):
    plan = {"reached_true": reached_true, "reached_moved": reached_moved, "first_part_is_target": is_target}
    return {"task": task, "condition": "A", "index": index, "plan_given": given, "plan": plan, "success": success}


def test_follow_cells_split_the_measures_by_the_plan_that_was_given():
    rows = [row("OpenDrawer", 0, "true", True, False, is_target=True),
            row("OpenDrawer", 1, "true", False, False, is_target=False),
            row("OpenDrawer", 0, "moved", False, True), row("OpenDrawer", 1, "moved", True, False),
            row("OpenDrawer", 2, "moved", None, None)]
    cells = follow_cells(rows)["OpenDrawer"]
    assert (cells["true_reached"]["wins"], cells["true_reached"]["n"]) == (1, 2)
    assert (cells["moved_reached"]["wins"], cells["moved_reached"]["n"]) == (1, 2)
    assert (cells["moved_went_true"]["wins"], cells["chance_moved"]["wins"]) == (1, 0)
    assert (cells["target_part"]["wins"], cells["target_part"]["n"]) == (1, 2)
    assert cells["episodes"] == {"true": 2, "moved": 3}


def test_rows_without_a_plan_are_ignored():
    assert follow_cells([{"task": "OpenDrawer", "index": 0, "success": True}]) == {}


def test_success_rates_and_pairing_use_only_the_chosen_plan():
    a = [row("T", i, "true", None, None, success=i < 3) for i in range(5)] + [row("T", 0, "moved", None, None, True)]
    b = [row("T", i, "true", None, None, success=i in (0, 4)) for i in range(5)]
    first, second = success_outcomes(a), success_outcomes(b)
    assert len(first) == 5 and success_rates(first)["all"]["wins"] == 3
    result = compare(first, second)
    assert (result["both"], result["only_first"], result["only_second"], result["neither"]) == (1, 2, 1, 1)
