"""AFFO-71: the route-B registration on synthetic clouds, the blindness of B-geo, the review rule (no simulator)."""

import ast
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from affordance_vla.affordance import category_register as cr
from affordance_vla.affordance import category_register_pred as crp
from affordance_vla.affordance import s5_bench as bench
from affordance_vla.affordance import s5_review as review
from affordance_vla.config import load_config

ROOT = Path(__file__).resolve().parents[2]
TABLE_Z = 0.92


def mug_cloud(centre=(0.3, 0.05), radius=0.036, height=0.09, handle_az=-1.5, rng=np.random.default_rng(0)):
    """Counter, a cylinder wall, a handle arc on one side (azimuth `handle_az`), and a box next to it."""
    cx, cy = centre
    table = np.c_[rng.uniform(0.1, 0.8, 4000), rng.uniform(-0.4, 0.4, 4000), np.full(4000, TABLE_Z)]
    ang = rng.uniform(0, 2 * np.pi, 1500)
    z = rng.uniform(0.0, height, 1500)
    wall = np.c_[cx + radius * np.cos(ang), cy + radius * np.sin(ang), TABLE_Z + z]
    t = rng.uniform(0, 1, 120)
    r_h = radius + 0.001 + 0.03 * np.sin(np.pi * t)
    handle = np.c_[cx + r_h * np.cos(handle_az), cy + r_h * np.sin(handle_az), TABLE_Z + 0.02 + 0.05 * t]
    box = np.c_[rng.uniform(0.5, 0.6, 600), rng.uniform(0.2, 0.3, 600), TABLE_Z + rng.uniform(0, 0.12, 600)]
    return np.concatenate([table, wall, handle, box])


def test_table_clusters_and_body_fit_find_the_mug_axis_and_radius():
    cfg, cloud = cr.RegisterConfig(), mug_cloud()
    z = cr.table_height(cloud, cfg)
    assert z == pytest.approx(TABLE_Z, abs=0.002)
    found = cr.clusters(cr.above_table(cloud, z, cfg), cfg)
    assert len(found) == 2  # the mug and the box
    above = cr.above_table(cloud, z, cfg)
    fits = [cr.fit_body(above[g], z, cfg) for g in found]
    good = [f for f in fits if f is not None and abs(f.radius - 0.036) < 0.003]
    assert len(good) == 1
    assert np.allclose(good[0].centre, (0.3, 0.05), atol=0.004) and good[0].height == pytest.approx(0.09, abs=0.01)


def test_handle_azimuth_is_the_dense_window_and_none_without_handle():
    cfg, cloud = cr.RegisterConfig(), mug_cloud(handle_az=-1.5)
    z = cr.table_height(cloud, cfg)
    above = cr.above_table(cloud, z, cfg)
    g = next(g for g in cr.clusters(above, cfg) if abs(above[g][:, 0].mean() - 0.3) < 0.05)
    fit = cr.fit_body(above[g], z, cfg)
    az, n = cr.handle_azimuth(above[g], fit, cfg)
    assert az == pytest.approx(-1.5, abs=0.15) and n >= cfg.handle_min_points
    assert (
        cr.handle_azimuth(above[g][:, :][np.linalg.norm(above[g][:, :2] - fit.centre, axis=1) < 0.045], fit, cfg)
        is None
    )


def test_stray_points_do_not_move_the_handle_azimuth():
    cfg, cloud = cr.RegisterConfig(), mug_cloud(handle_az=-1.5)
    z = cr.table_height(cloud, cfg)
    above = cr.above_table(cloud, z, cfg)
    g = next(g for g in cr.clusters(above, cfg) if abs(above[g][:, 0].mean() - 0.3) < 0.05)
    pts = above[g]
    fit = cr.fit_body(pts, z, cfg)
    stray = np.array([[fit.centre[0] + 0.09, fit.centre[1] + 0.02, z + 0.03]])  # one far point, other side
    az, _ = cr.handle_azimuth(np.concatenate([pts, stray]), fit, cfg)
    assert az == pytest.approx(-1.5, abs=0.15)


def test_register_frame_puts_the_handle_on_plus_x_and_scales_to_units():
    fit = cr.BodyFit(np.array([0.3, 0.05]), 0.036, TABLE_Z, TABLE_Z + 0.09, 10, 12, 0.001)
    frame = crp.register_frame(fit, -1.5, crp.FrameCalibration(radius_ratio=1.0, origin_dz_m=0.0))
    handle_tip = np.array([0.3 + 0.036 * 1.8 * np.cos(-1.5), 0.05 + 0.036 * 1.8 * np.sin(-1.5), TABLE_Z + 0.045])
    assert np.allclose(frame.point_to_category(handle_tip[None])[0], [1.8, 0.0, 0.5], atol=1e-6)


def test_registered_defaults_equal_the_yaml_file():
    cfg = load_config(ROOT / "configs/affordance/s5_register.yaml")
    assert cr.RegisterConfig.from_dict(cfg["register"]) == cr.RegisterConfig()
    for key, cls in (("frame", crp.FrameCalibration), ("read", crp.ReadConfig), ("choice", crp.ChoiceConfig)):
        assert cls.from_dict(cfg[key]) == cls()
        assert set(cfg[key]) == {f.name for f in fields(cls)}
    with pytest.raises(ValueError):
        cr.RegisterConfig.from_dict({"not_a_parameter": 1})


def test_b_geo_code_never_names_a_truth_key():
    """The prediction path (cloud ops, registration, B-geo runner, the loader it uses) holds no string that names a key
    of the truth or the segmentation (`s5_bench.NOT_INPUTS`); B-oracle is the one function that may."""
    banned = set(bench.NOT_INPUTS)
    for path in (
        "affordance_vla/affordance/category_register.py",
        "affordance_vla/affordance/category_register_pred.py",
    ):
        tree = ast.parse((ROOT / path).read_text())
        strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        assert not strings & banned, (path, strings & banned)
    runner = ast.parse((ROOT / "scripts/affordance/s5_2_register.py").read_text())
    geo = next(n for n in ast.walk(runner) if isinstance(n, ast.FunctionDef) and n.name == "run_geo")
    assert not {n.value for n in ast.walk(geo) if isinstance(n, ast.Constant)} & banned
    assert not any(isinstance(n, ast.Name) and n.id == "load_frame" for n in ast.walk(geo))


def test_review_rule_is_deterministic_and_always_shows_a_failure():
    names = [f"M_seen_{i:03d}" for i in range(10)]
    main = {n: "hit" for n in names} | {names[4]: "offset", names[7]: "wrong", names[8]: "wrong"}
    ref = {n: "hit" for n in names} | {names[4]: "wrong", names[2]: "wrong"}
    picked = review.select(names, main, ref)
    assert [p["name"] for p in picked] == [names[0], names[1], names[4], names[7], names[2]]
    assert picked == review.select(names, main, ref)
    assert "failed" in picked[2]["why"]
