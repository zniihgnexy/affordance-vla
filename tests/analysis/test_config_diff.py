from affordance_vla.analysis.config_diff import differences, flatten, outside_sections


def test_flatten_and_differences_report_changed_added_and_removed_keys():
    a = {"x": 1, "plan": {"mode": "A", "p": 0.5}, "_source": {"c": 1}}
    b = {"x": 1, "plan": {"mode": "F", "p": 0.5, "k": 4}, "run": "r", "_source": {"c": 2}}
    assert flatten(a) == {"x": 1, "plan.mode": "A", "plan.p": 0.5, "_source.c": 1}
    assert differences(a, b) == {"plan.mode": ("A", "F"), "plan.k": (None, 4), "run": (None, "r")}


def test_outside_sections_names_the_keys_a_comparison_may_not_differ_in():
    diff = {"plan.mode": 1, "plan": 2, "trainer.seed": 3, "planet": 4}
    assert outside_sections(diff, ("plan",)) == ["trainer.seed", "planet"]
