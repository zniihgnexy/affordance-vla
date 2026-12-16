"""AFFO-73 (S5-4): K-Pred-Reg's plan files, the record-source switch (default = S5-1's path, unchanged) and the statistics."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from affordance_vla.affordance import s5_4_plans as plans
from affordance_vla.analysis import s5_1_stats as st
from affordance_vla.analysis import s5_4_stats as st4
from affordance_vla.config import load_config

ROOT = Path(__file__).resolve().parents[2]
S5_1_EVAL_SHA = "23ba00475b421a237e9694b8feb2ff03001db0cb5f79b92242d0c886c55e2ab0"  # sha256 of the resolved s5_1/eval.yaml at 9524c49


# ---- the switch and the configs: existing runs resolve as before ----------------------------------------------------
def test_s5_1_eval_config_resolves_as_before():
    cfg = load_config(ROOT / "configs/rc365/s5_1/eval.yaml")
    assert hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() == S5_1_EVAL_SHA


def test_s5_4_config_adds_one_group_and_leaves_the_others_as_they_were():
    old, new = load_config(ROOT / "configs/rc365/s5_1/eval.yaml"), load_config(ROOT / "configs/rc365/s5_4/eval.yaml")
    assert set(new["groups"]) == {*old["groups"], "K-Pred-Reg"}
    for g in old["groups"]:
        assert new["groups"][g] == old["groups"][g]
    assert {k: v for k, v in new.items() if k not in ("groups", "base")} == {k: v for k, v in old.items() if k != "groups"}
    reg = new["groups"]["K-Pred-Reg"]
    assert reg["ckpt"] == old["groups"]["K-GT"]["ckpt"] and reg["record_source"] == "category_reg"
    assert reg["cells"] == ["M_seen", "M_tall_thin"] and new["clients"] == 12


def test_client_groups_and_feeds(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts/rc365"))
    import s5_1_client as client

    assert client.GROUPS == {"C0": "none", "I-GT": "F", "K-GT": "F", "K-Pred": "F", "K-Pred-Reg": "F",
                             "K-GT-Dwrong": "F", "K-GT-Dnone": "F"}  # the last two: AFFO-83 (S6-2)
    made = []
    monkeypatch.setattr(client, "CategoryPredictedFeed", lambda *a: made.append(a) or "pred")
    monkeypatch.setattr(client, "CategoryPlanFeed", lambda *a, **k: "plan")
    for group, want in (("K-Pred", "pred"), ("K-Pred-Reg", "pred"), ("K-GT", "plan"), ("C0", "plan")):
        assert client.make_feed(group, {}, "CoffeeSetupMug", "M_seen", Path("p")) == want
    with pytest.raises(SystemExit):
        client.make_feed("K-Pred-Reg", {}, "CoffeeSetupMug", "M_seen", None)


def test_the_switch_defaults_to_the_2d_head_and_passes_the_rest_on():
    code = (
        "import sys, types; sys.path.insert(0, 'scripts/affordance')\n"
        "got = []\n"
        "m = types.ModuleType('s5_1_predict_plans'); m.main = lambda: got.append(sys.argv[1:]); sys.modules['s5_1_predict_plans'] = m\n"
        "import s5_4_predict_plans as p\n"
        "sys.argv = ['x', '--seed', '3', '--run', 'r']; p.main()\n"
        "print(got)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(ROOT)})
    assert out.stdout.strip() == "[['--seed', '3', '--run', 'r']]"


# ---- plan files -------------------------------------------------------------------------------------------------------
def test_load_inputs_reads_only_the_input_keys(tmp_path):
    arrays = {k: np.zeros(1) for k in ("rgb", "depth", "K", "T", "s21_R", "s21_t")}
    arrays |= {"lang": "open", "frame_sha": "ab", "task": "CoffeeSetupMug", "seed": 7, "index": 2,
               "gt_contact_world": np.ones(3), "geom": np.ones(2), "target_mask": np.ones(2)}
    np.savez(tmp_path / "f.npz", **arrays)
    got = plans.load_inputs(tmp_path / "f.npz")
    assert set(got) == set(plans.INPUT_KEYS) and got["seed"] == 7 and got["lang"] == "open"


def test_register_stamps_the_frame_tag_and_reads_the_registered_config(monkeypatch):
    seen = {}
    monkeypatch.setattr(plans.cr, "lift_views", lambda inputs, rc: np.zeros((1, 3)))
    monkeypatch.setattr(plans.crp, "predict", lambda model, pts, rc, cc, cal, meta, rd: seen.update(meta=meta, rd=rd) or {"record": None, "status": "no_target", "info": {}})
    cfg = load_config(ROOT / "configs/affordance/s5_register.yaml")
    plans.register(None, {"task": "CoffeeSetupMug", "seed": 5}, cfg)
    assert seen["meta"]["frame_tag"] == plans.S2_1_FRAME and seen["rd"].min_points == 5


def test_a_frame_without_a_record_writes_a_plan_file_with_no_record(monkeypatch):
    monkeypatch.setattr(plans, "register", lambda model, inputs, cfg: {"record": None, "status": "handle_not_visible", "info": {}})
    inputs = {"task": "CoffeeSetupMug", "seed": 5, "index": 1, "lang": "x", "frame_sha": "h", "s21_R": np.eye(3), "s21_t": np.zeros(3)}
    body = plans.plan_file(None, inputs, {"contact_world": [0, 0, 0], "contact_q7": [0, 0, 0], "kind": "grasp"}, {}, {"record_source": "category_reg"})
    assert body["record"] is None and body["chosen"] is None and body["candidates"] == [] and body["status"] == "handle_not_visible"
    json.dumps(body)


# ---- statistics ---------------------------------------------------------------------------------------------------------
def row(group, cell, index, success, contact=None, truth=(0, 0, 0), event=None):
    plan = {"start": {"point_world": list(truth), "centre_world": list(truth)}, "pred_contact_world": contact,
            "first_event_to_point_m": event}
    return {"group": group, "condition": cell, "index": index, "success": success, "plan": plan}


def test_view_relabels_the_new_group_and_drops_the_2d_head():
    rows = [row("K-Pred", "M", 0, 0), row("K-Pred-Reg", "M", 0, 1), row("C0", "M", 0, 0)]
    got = {r["group"]: r["success"] for r in st4.view(rows)}
    assert got == {"C0": 0, "K-Pred": 1}
    assert st4.view(rows, "K-Pred") == rows


def test_retained_gain_of_each_head_uses_the_same_rule_and_resamples():
    cell = "M_tall_thin"
    rows = [row("C0", cell, i, 0) for i in range(10)] + [row("K-GT", cell, i, int(i < 6)) for i in range(10)]
    rows += [row("K-Pred", cell, i, int(i < 1)) for i in range(10)] + [row("K-Pred-Reg", cell, i, int(i < 3)) for i in range(10)]
    r = st4.summary(rows)["retained"][cell]
    assert r["K-Pred"]["retained"] == pytest.approx(1 / 6) and r["K-Pred-Reg"]["retained"] == pytest.approx(0.5)
    assert r["K-Pred-Reg"] == st.retained_gain(st4.view(rows), "K-Pred", "K-GT", "C0", cell)


def test_a_nonpositive_gain_of_k_gt_leaves_the_ratio_undefined():
    cell = "M_tall_thin"
    rows = [row(g, cell, i, 1 - int(i < 2) * (g == "K-GT")) for g in ("C0", "K-GT", "K-Pred-Reg", "K-Pred") for i in range(6)]
    assert st4.summary(rows)["retained"][cell]["K-Pred-Reg"]["retained"] is None


def test_pick_and_attribution_of_the_new_group_follow_the_record_distance():
    cell = "M_tall_thin"
    rows = [row("K-Pred-Reg", cell, 0, 0, contact=[0.01, 0, 0], event=0.01), row("K-Pred-Reg", cell, 1, 0, contact=[0.06, 0, 0], event=0.2),
            row("K-Pred-Reg", cell, 2, 0, contact=[0.5, 0, 0], event=0.2), row("K-Pred-Reg", cell, 3, 0, contact=None, event=None)]
    g = st4.per_group(rows, "K-Pred-Reg", cell)
    assert {k: g["pick"][k] for k in st.PICKS} == {"hit": 1, "position off": 1, "wrong target": 1, "nothing decoded": 1}
    assert g["attribution"]["classes"]["followed_failed"] == 1 and g["attribution"]["classes"]["record_wrong"] == 3


def test_selection_uses_the_four_groups_of_the_pack():
    cell = "M_seen"
    rows = [row(g, cell, i, int(i % 2 == 0 and g != "C0")) for g in st4.SELECT_GROUPS for i in range(8)]
    sel = st4.summary(rows)["selection"][cell]
    assert sel["indices"][:2] == [0, 1] and len(sel["indices"]) <= 4
