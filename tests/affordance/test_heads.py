"""The S2-1 map heads: targets and supervision rules, layers and losses, outputs -> maps -> the module's decoder,
scoring."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from affordance_vla.affordance import geometry as geo
from affordance_vla.affordance import record as rec
from affordance_vla.affordance.heads.evaluate import evaluate_frame, scored_targets
from affordance_vla.affordance.heads.layers import build_head
from affordance_vla.affordance.heads.losses import cell_loss, cell_points, regression_loss
from affordance_vla.affordance.heads.predict import (
    cell_view_map,
    decode_cells,
    decode_head_frame,
    decode_regression,
    top_lines,
)
from affordance_vla.affordance.heads.targets import frame_targets
from affordance_vla.affordance.lift import lift_depth
from affordance_vla.affordance.record import unit
from affordance_vla.affordance.schema import sym6
from tests.affordance.synth import HANDLE, SIZE, scene, two_cameras, wall_depth

REPO = Path(__file__).resolve().parents[2]
P, L, A = np.array(HANDLE["point"]), unit(HANDLE["closing"]), unit(HANDLE["approach"])
OTHER = dict(HANDLE, inst=2, kind="door_handle", point=[1.0, -0.30, 1.15], half_y=0.06, half_z=0.04)


def target_json(spec, source="demo", named=False):
    g = rec.Grasp(
        "g0", spec["kind"], list(spec["point"]), list(unit(spec["approach"])), list(unit(spec["closing"])), 0.08, 0.06
    )
    r = rec.Record(
        rec.Part(f"p{spec['inst']}", spec["kind"], "base", "oracle", 1.0, ""), [g], None, selected="g0", frame="base"
    )
    return {"inst": spec["inst"], "kind": spec["kind"], "source": source, "named": named, "record": r.to_dict()}


@pytest.fixture(scope="module")
def two_target_frame():
    views = scene([HANDLE, OTHER], with_3d=True, with_cdepth=True, require_pixels=True)
    info = {"targets": [target_json(HANDLE, "demo", True), target_json(OTHER, "template")]}
    return views, info


def test_template_targets_are_scored_but_their_direction_is_not_a_label(two_target_frame):
    views, info = two_target_frame
    t = frame_targets(views, info, 16)
    assert (
        t["score"].shape == (2, 16, 16) and t["dir3d"].shape == (2, 6, 16, 16) and t["offset"].shape == (2, 2, 16, 16)
    )
    near_demo = t["named"] > 0.3
    near_other = (t["score"] > 0.3) & ~near_demo
    assert near_demo.any() and near_other.any()
    assert t["field_ok"][near_demo].all()  # the demonstrated target owns its cells: every field is supervised
    assert not t["field_ok"][near_other].any()  # the template's cells: score and position only
    assert t["valid"][near_other].all()


def test_a_template_faucet_is_left_out_entirely(two_target_frame):
    views, info = two_target_frame
    faucet = dict(info["targets"][1], kind="faucet_handle")
    t = frame_targets(views, {"targets": [info["targets"][0], faucet]}, 16)
    zone = (frame_targets(views, info, 16)["score"] > 0.3) & (t["named"] < 0.3)
    assert zone.any() and not t["valid"][zone].any()


def test_cell_points_match_the_modules_lift():
    cam = two_cameras()[0]
    patch, g = 16, SIZE // 16
    K, T = torch.tensor(cam.K, dtype=torch.float32), torch.tensor(cam.T_base_cam, dtype=torch.float32)
    p = cell_points(
        K[None, None], T[None, None], patch, torch.full((1, 1, 2, g, g), 0.5), torch.full((1, 1, g, g), 1.3)
    )
    cells = lift_depth(cam, np.full((g, g), 1.3, np.float32), patch)
    assert np.abs(p[0, 0].numpy() - cells).max() < 1e-4


def batch_from(views, info, patch):
    t = frame_targets(views, info, patch)
    out = {k: torch.tensor(np.asarray(v, np.float32))[None] for k, v in t.items() if k not in ("inst", "depth")}
    out["valid"], out["field_ok"] = out["valid"] > 0.5, out["field_ok"] > 0.5
    K = np.stack([v.camera.K for v in views]).astype(np.float32)
    T = np.stack([v.camera.T_base_cam for v in views]).astype(np.float32)
    out["K"], out["T"] = torch.tensor(K)[None], torch.tensor(T)[None]
    return out, t


@pytest.mark.parametrize("name,grid,dim", [("dense", 16, 32), ("grid", 8, 48)])
def test_cell_head_trains_a_step_and_the_loss_falls(two_target_frame, name, grid, dim):
    views, info = two_target_frame
    patch = SIZE // grid
    t, _ = batch_from(views, info, patch)
    torch.manual_seed(0)
    head = build_head(name, dim, grid, 16, dim=32, dropout=0.0)
    feats, text = torch.randn(1, 2, grid * grid, dim), torch.randn(1, 16)
    w = {"score": 1.0, "sel": 1.0, "sel_ce": 0.5, "dir": 2.0, "appr": 1.0, "cdepth": 1.0, "offset": 1.0, "conf": 0.3}
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        loss, parts = cell_loss(head(feats, text), t, patch, w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss)
    assert np.isfinite(float(loss)) and float(loss) < 0.6 * first and set(parts) == set(w)


def test_regression_head_fits_one_record():
    head = build_head("regression", 24, 8, 16, dim=32, dropout=0.0)
    t = {
        "point": torch.tensor([[0.6, 0.1, 1.2]]),
        "closing6": torch.tensor(sym6(L)[None], dtype=torch.float32),
        "approach": torch.tensor(A[None], dtype=torch.float32),
        "visible": torch.ones(1),
    }
    feats, text = torch.randn(1, 2, 64, 24), torch.randn(1, 16)
    w = {"point": 1.0, "dir": 2.0, "appr": 1.0, "visible": 0.2, "conf": 0.3}
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    for _ in range(150):
        loss, _ = regression_loss(head(feats, text), t, w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = head(feats, text)
    assert (out["point"] - t["point"]).norm() < 0.05 and float(loss) < 0.5


def perfect_outputs(t: dict, patch: int = 16) -> dict:
    """The raw outputs a perfect cell head would give for the targets `t` (numpy, (V, ...))."""
    s = np.clip(t["score"].astype(np.float64), 1e-4, 1 - 1e-4)
    return {
        "score": np.log(s / (1 - s)),
        "dir": t["dir3d"],
        "appr": t["appr3d"],
        "cdepth": t["cdepth"],
        "offset": t["offset"] / patch,
        "conf": np.full_like(s, 4.0),
        "sel": np.log(np.clip(t["named"], 1e-4, 1) / 0.5),
    }


def test_perfect_cell_outputs_decode_to_the_true_record(two_target_frame):
    views, info = two_target_frame
    cams = [v.camera for v in views]
    t = frame_targets(views, info, 16)
    cands, sel, maps = decode_head_frame("dense", perfect_outputs(t), cams, 16, t["depth"])
    assert len(maps) == 2 and maps[0].inst.max() == 1
    k = int(np.argmin([np.linalg.norm(c.point - P) for c in cands]))
    best = cands[k]
    assert np.linalg.norm(best.point - P) < 0.03  # a 16 px grid with offsets: S1-1 round trip, about 1 cm
    assert geo.line_angle_deg(best.closing, L) < 5.0 and geo.angle_deg(best.approach, A) < 5.0
    assert sel[k] == max(sel)  # the named target has the instruction's best score


def test_a_cell_head_may_see_no_instance_ids_and_the_decoder_still_works(two_target_frame):
    views, info = two_target_frame
    t = frame_targets(views, info, 32)
    out = perfect_outputs(t, 32)
    vm = cell_view_map(
        {k: out[k][0] for k in ("score", "dir", "appr", "cdepth", "offset", "conf")}, views[0].camera, t["depth"][0], 32
    )
    assert vm.kinds == {1: "affordance"} and vm.patch == 32
    assert len(decode_cells([vm])) >= 1


def test_regression_record_goes_through_the_decoder():
    cams = two_cameras()
    depths = [wall_depth(c) for c in cams]
    pred = {"point": P + [0, 0.004, 0], "dir": sym6(L), "appr": A, "conf": 3.0, "visible": 5.0}
    c = decode_regression(pred, cams, depths)
    assert len(c) == 1 and np.linalg.norm(c[0].point - pred["point"]) < 0.005
    assert geo.line_angle_deg(c[0].closing, L) < 1.0 and 0 < c[0].confidence <= 1


def test_top_lines_recovers_the_line():
    line = top_lines(sym6(L).reshape(6, 1, 1))[0, 0]
    assert geo.line_angle_deg(line, L) < 1e-6


def test_evaluate_frame_scores_matches_drops_unlabelled_cells_and_picks_the_named(two_target_frame):
    views, info = two_target_frame
    cams = [v.camera for v in views]
    t = frame_targets(views, info, 16)
    cands, sel, _ = decode_head_frame("dense", perfect_outputs(t), cams, 16, t["depth"])
    targets = [
        dict(x, record=rec.Record.from_dict(x["record"]), contact_on_target=[True, True]) for x in info["targets"]
    ]
    frame, rows, cand_rows = evaluate_frame(cands, sel, targets, cams, t["valid"], 16, 16)
    assert frame["n_targets"] == 2 and frame["named_top"] == 1 and frame["recall"] >= 0.5
    assert rows[0]["named"] == 1 and rows[0]["contact_m"] < 0.03 and rows[0]["source"] == "demo"
    assert len(cand_rows) == frame["n_candidates"]
    # a candidate on an unlabelled cell is dropped, and a template faucet is not scored
    none_valid = np.zeros_like(t["valid"])
    assert evaluate_frame(cands, sel, targets, cams, none_valid, 16, 16)[0]["n_candidates"] == 0
    faucet = [dict(targets[1], kind="faucet_handle")]
    assert scored_targets(faucet) == []


def test_heads_do_not_import_a_vla_or_a_simulator():
    code = (
        "import sys; import affordance_vla.affordance.heads.layers, affordance_vla.affordance.heads.predict, "
        "affordance_vla.affordance.heads.train, affordance_vla.affordance.heads.evaluate; "
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('starVLA', 'robosuite', 'robocasa', 'mujoco', 'transformers')]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_module_itself_still_does_not_import_torch():
    code = "import sys, affordance_vla.affordance; sys.exit(1 if 'torch' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], cwd=REPO).returncode == 0
