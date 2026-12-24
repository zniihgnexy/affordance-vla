"""Tests of the S7-1 geometry, redundancy and statistics code on synthetic data (AFFO-89)."""
import numpy as np

from affordance_vla.analysis import s7_1_redundancy as red
from affordance_vla.analysis import s7_1_stats as st
from affordance_vla.analysis.s7_1_geometry import geometric_default, line_angle_deg
from affordance_vla.analysis.s7_1_samples import TrainSample
from affordance_vla.sim.object_surface import Surface

GEO = {"neighbour_radius_m": 0.015, "min_neighbours": 20, "bar_elongation": 2.0}


def plane_surface(n: int = 40) -> Surface:
    """A flat wall x = 0.04 plus the opposite wall x = -0.04 (a thin box), normals along x."""
    g = np.linspace(-0.04, 0.04, n)
    yy, zz = np.meshgrid(g, g)
    pts = np.concatenate([np.stack([np.full(yy.size, s * 0.04), yy.ravel(), zz.ravel()], 1) for s in (1, -1)])
    nrm = np.concatenate([np.tile([s, 0.0, 0.0], (yy.size, 1)) for s in (1, -1)])
    return Surface(pts, nrm)


def bar_surface() -> Surface:
    """A bar along z with a circular cross-section of radius 5 mm (normals radial)."""
    z = np.linspace(-0.05, 0.05, 80)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    zz, aa = np.meshgrid(z, a)
    pts = np.stack([0.005 * np.cos(aa).ravel(), 0.005 * np.sin(aa).ravel(), zz.ravel()], 1)
    nrm = np.stack([np.cos(aa).ravel(), np.sin(aa).ravel(), np.zeros(aa.size)], 1)
    return Surface(pts, nrm)


def test_wall_default_is_the_outward_normal():
    s = plane_surface()
    d = geometric_default(s.points, s.normals, np.array([0.04, 0.0, 0.0]))
    assert not d.bar_like and np.allclose(d.closing, [1, 0, 0]) and np.allclose(d.approach, [-1, 0, 0])


def test_bar_default_is_perpendicular_to_the_axis():
    s = bar_surface()
    d = geometric_default(s.points, s.normals, np.array([0.005, 0.0, 0.0]))
    assert d.bar_like and abs(d.closing @ np.array([0, 0, 1])) < 1e-6 and line_angle_deg(d.closing, [1, 0, 0]) < 5


def sample(kind, contact, closing, approach=(0, 0, 0), instance="i"):
    return TrainSample("T", kind, f"{kind}{contact}", 0, instance, "grasp", np.asarray(contact, float),
                       np.asarray(closing, float), np.asarray(approach, float))


def test_same_contact_counts_differing_neighbours():
    a, b = sample("demo", (0, 0, 0), (1, 0, 0)), sample("a", (0.005, 0, 0), (0, 1, 0))
    c, d = sample("b", (0.5, 0, 0), (1, 0, 0)), sample("b", (0.502, 0, 0), (1, 0, 0))
    out = red.same_contact([a, b, c, d], 0.01, 30.0)["T"]
    assert out["with_neighbour"] == 4 and out["with_differing_neighbour"] == 2
    assert out["directions_per_group"] == {1: 1, 2: 1} and out["differing_pair_kinds"] == {"a+demo": 1}


def test_residual_rows_use_the_default():
    s = plane_surface()
    rows = red.residual_rows([sample("demo", (0.04, 0, 0), (0, 1, 0), (-1, 0, 0))], {("T", "i"): s}, GEO)
    assert rows[0]["closing_deg"] == 90.0 and rows[0]["approach_deg"] < 1e-6


def episode(group, cell, index, err, win, pos=0.01):
    return {"group": group, "cell": cell, "index": index, "success": win, "closing": err, "approach": None,
            "pos": pos, "cls": "x"}


CFG = {"bootstrap": {"count": 200, "seed": 1}, "min_stratum": 9, "verdict": {"useful_points": 10.0, "none_points": 5.0},
       "position": {"followed_m": 0.05, "bins_m": [0.03, 0.05, 0.10]}, "mug_cells": ["A"]}


def test_tertiles_and_verdict_useful_when_low_error_wins():
    items = [episode("g", "A", i, float(i), int(i < 15)) for i in range(30)]
    res = st.analysis(items, "closing", CFG)
    assert res["n_low"] == 10 and res["n_high"] == 10 and res["rate_low"] == 1.0 and res["rate_high"] == 0.0
    assert res["difference"] == 100.0 and res["verdict"] == "useful"


def test_not_visible_when_no_relation():
    items = [episode("g", "A", i, float(i), i % 2) for i in range(30)]
    assert st.analysis(items, "closing", CFG)["verdict"] == "not visible"


def test_small_strata_are_dropped_and_position_control_filters():
    items = [episode("g", "A", i, float(i), 1, pos=0.2 if i < 20 else 0.01) for i in range(30)]
    assert st.analysis(items[:8], "closing", CFG)["info"]["dropped_small_strata"] == 8
    kept = st.analysis(items, "closing", CFG, "A")["info"]
    assert kept["episodes"] == 10 and kept["dropped_small_strata"] == 0  # only the 10 episodes near the point stay
