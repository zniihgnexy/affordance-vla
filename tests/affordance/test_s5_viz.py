"""The review-pack helpers of S5-2 that carry a rule (AFFO-71): the failure types and the Wilson interval."""

import numpy as np
import pytest

from affordance_vla.viz.s5_failure import TYPES, failure_type
from affordance_vla.viz.s5_summary import wilson

ORIGIN, X = np.array([0.2, 0.0, 0.92]), np.array([1.0, 0.0, 0.0])


def test_hit_is_not_a_failure():
    assert failure_type("ok", "hit", ORIGIN, X, [0.2, 0.0], 0.0) == TYPES[0]


@pytest.mark.parametrize("status,expected", [("no_target", TYPES[1]), ("handle_not_visible", TYPES[2])])
def test_no_answer_types_come_from_the_status(status, expected):
    assert failure_type(status, "wrong", ORIGIN, X) == expected


def test_far_axis_is_a_wrong_cluster_then_a_bad_fit():
    assert failure_type("ok", "wrong", ORIGIN, X, [0.3, 0.0], 0.0) == TYPES[3]
    assert failure_type("ok", "offset", ORIGIN, X, [0.22, 0.0], 0.0) == TYPES[4]


def test_azimuth_then_read_on_the_handle():
    assert failure_type("ok", "offset", ORIGIN, X, [0.2, 0.0], np.radians(40)) == TYPES[5]
    assert failure_type("ok", "offset", ORIGIN, X, [0.2, 0.0], np.radians(10)) == TYPES[6]


def test_wilson_interval_contains_the_rate_and_stays_in_zero_one():
    lo, hi = wilson(41, 60)
    assert 0 <= lo < 41 / 60 < hi <= 1
    assert wilson(60, 60)[1] == pytest.approx(1.0)
