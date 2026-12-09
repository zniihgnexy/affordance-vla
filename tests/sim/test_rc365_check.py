import numpy as np

from affordance_vla.sim import rc365_check as check


def test_identical_results_have_zero_difference():
    result = {"task": "T", "events": [{"step": 3, "ee_pos": [0.1, 0.2, 0.3], "part": "knob"}], "seconds": 4.0}
    report = check.compare_events(result, {**result, "seconds": 9.0})
    assert report["identical_structure"] and report["max_abs_diff"] == 0.0 and report["differing"] == []


def test_a_small_numeric_difference_is_measured_and_a_large_one_is_flagged():
    server = {"events": [{"step": 3, "ee_pos": [0.1, 0.2, 0.3]}]}
    close = {"events": [{"step": 3, "ee_pos": [0.1, 0.2, 0.3 + 1e-9]}]}
    far = {"events": [{"step": 3, "ee_pos": [0.1, 0.2, 0.31]}]}
    assert check.compare_events(close, server)["differing"] == []
    flagged = check.compare_events(far, server)
    assert flagged["differing"] == ["events.0.ee_pos"] and np.isclose(flagged["max_abs_diff"], 0.01)


def test_contact_points_are_reported_separately_from_everything_else():
    server = {"events": [{"points": [[0.1, 0.2, 0.3]], "ee_pos": [0.0, 0.0, 0.0]}]}
    mine = {"events": [{"points": [[0.1, 0.2, 0.301]], "ee_pos": [0.0, 0.0, 0.0]}]}
    report = check.compare_events(mine, server)
    assert report["differing"] == [] and report["max_abs_diff"] == 0.0
    assert np.isclose(report["contact_points_max_diff"], 0.001)


def test_a_different_step_or_missing_field_is_reported():
    server = {"events": [{"step": 3, "part": "a"}]}
    assert check.compare_events({"events": [{"step": 4, "part": "a"}]}, server)["differing"] == ["events.0.step"]
    assert not check.compare_events({"events": [{"step": 3}]}, server)["identical_structure"]
