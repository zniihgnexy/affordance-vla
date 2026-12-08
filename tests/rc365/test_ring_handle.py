"""Reading a handle's shape from its geoms, and building candidate grasps on it (AFFO-45)."""

import numpy as np
import pytest

from affordance_vla.sim import ring_candidates as cand
from affordance_vla.sim import ring_handle as rh

BOX = rh.BOX
OUT = (0.0, -1.0, 0.0)  # the drawer opens along -y of the handle body: the bar is at the -y end


def ring(post_quat=(1.0, 0.0, 0.0, 0.0)) -> list[rh.Prim]:
    """A bar 11.6 cm long, 3.2 cm wide, 1.3 cm thick at y = -0.025; two posts at its ends reaching the panel at
    y = +0.03."""
    return [
        rh.Prim(BOX, (0.016, 0.0066, 0.058), (0, -0.0247, 0)),
        rh.Prim(BOX, (0.016, 0.0300, 0.0019), (0, 0.0020, 0.056), post_quat),
        rh.Prim(BOX, (0.016, 0.0300, 0.0019), (0, 0.0020, -0.056), post_quat),
    ]


def test_a_bar_on_two_posts_is_a_ring_with_the_right_dimensions():
    s = rh.analyse(ring(), OUT)
    assert s.is_ring, s.reason
    assert s.out == [0.0, -1.0, 0.0] or s.out == [-0.0, -1.0, -0.0]
    assert s.bar == [0.0, 0.0, 1.0] and s.wid == [1.0, 0.0, 0.0]
    assert s.bar_length == pytest.approx(0.116, abs=0.003)
    assert s.bar_width == pytest.approx(0.032, abs=0.002)
    assert s.bar_thickness_out == pytest.approx(0.0132, abs=0.002)
    assert s.gap == pytest.approx(0.0247 - 0.0066 + 0.0320, abs=0.004)  # bar's inner face to the posts' feet
    assert s.post_spacing == pytest.approx(2 * (0.056 - 0.0019), abs=0.004)
    assert s.middle_open and abs(s.window_centre) < 0.002
    assert s.bar_centre[1] == pytest.approx(-0.0247, abs=0.002)


def test_a_solid_backing_plate_or_a_knob_is_not_a_ring():
    plate = ring() + [rh.Prim(BOX, (0.016, 0.0251, 0.058), (0, 0.0070, 0))]  # fills the space between bar and panel
    assert not rh.analyse(plate, OUT).is_ring
    knob = [rh.Prim(rh.CYLINDER, (0.014, 0.016, 0.0), (0, 0, 0), (0.7071, 0.7071, 0, 0))]
    s = rh.analyse(knob, OUT)
    assert not s.is_ring and "knob" in s.reason


def test_a_bar_that_overhangs_its_posts_is_still_a_ring():
    prims = [
        rh.Prim(BOX, (0.01, 0.005, 0.104), (0, -0.0090, 0)),
        rh.Prim(BOX, (0.01, 0.0100, 0.0050), (0, 0.0030, 0.078)),
        rh.Prim(BOX, (0.01, 0.0100, 0.0050), (0, 0.0030, -0.078)),
    ]
    s = rh.analyse(prims, OUT)
    assert s.is_ring and s.post_spacing == pytest.approx(2 * 0.073, abs=0.004)


def test_the_opening_direction_must_follow_a_body_axis():
    s = rh.analyse(ring(), (0.7, -0.7, 0.0))
    assert not s.is_ring and "axis" in s.reason


def down_in_part() -> np.ndarray:
    return np.array([-1.0, 0.0, 0.0])  # the world's down lies along -x of this handle body


def build(spec, shape=None, gap_range=(0.0, 0.079), pad=0.015):
    shape = shape or rh.analyse(ring(), OUT)
    return cand.build_grasp(
        "g", spec, shape, down_in_part(), gap_range, open_margin_m=0.02, post_margin_m=0.025, pad_offset_m=pad
    )


PINCH = {"kind": "bar_mid", "at": "middle", "closing": "wid", "approach": {"axis": "out", "sign": -1}}


def test_a_front_pinch_closes_across_the_bar_with_the_tips_toward_the_panel():
    g = build(PINCH)
    assert g.closing == [1.0, 0.0, 0.0]
    assert g.approach == [0.0, 1.0, 0.0]  # opposite to the opening direction: from the palm toward the panel
    assert g.hold_width == pytest.approx(0.032, abs=0.002) and g.width == pytest.approx(g.hold_width + 0.04, abs=1e-6)
    rot = np.array(g.target_pose["rot"])
    assert np.allclose(rot.T @ rot, np.eye(3)) and np.linalg.det(rot) == pytest.approx(1.0)
    # the fingertips' middle is one pad offset ahead of the contact point along the approach direction
    assert np.allclose(np.array(g.target_pose["pos"]) - g.point, 0.015 * np.array(g.approach))
    c1, c2 = np.array(g.contact_patch["centres"])
    assert np.linalg.norm(c1 - c2) == pytest.approx(g.hold_width)


def test_a_post_candidate_sits_inside_the_post_at_the_chosen_end():
    shape = rh.analyse(ring(), OUT)
    pos = build({**PINCH, "kind": "near_post", "at": "post_pos"}, shape)
    neg = build({**PINCH, "kind": "near_post", "at": "post_neg"}, shape)
    half = shape.post_spacing / 2
    assert pos.point[2] == pytest.approx(shape.window_centre + half - 0.025, abs=1e-6)
    assert neg.point[2] == pytest.approx(shape.window_centre - half + 0.025, abs=1e-6)


def test_the_through_loop_candidate_closes_along_the_opening_direction_from_above():
    g = build({"kind": "through_loop", "at": "middle", "closing": "out", "approach": {"axis": "wid", "sign": "down"}})
    assert g.closing == [0.0, 1.0, 0.0] or g.closing == [-0.0, 1.0, -0.0]  # an undirected line along u
    assert g.approach == [-1.0, 0.0, 0.0]  # pointing down in the world
    assert g.hold_width == pytest.approx(0.0132, abs=0.002)


def test_a_bar_wider_than_the_gripper_opens_is_refused():
    with pytest.raises(cand.GraspNotPossible, match="across"):
        build(PINCH, gap_range=(0.0, 0.02))


def test_a_handle_that_is_not_a_ring_is_refused():
    with pytest.raises(cand.GraspNotPossible, match="not a closed-loop"):
        build(PINCH, shape=rh.analyse([rh.Prim(BOX, (0.01, 0.01, 0.01), (0, 0, 0))], OUT))
