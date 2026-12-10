"""AFFO-66: category labels become plan-table rows by the rule of build_plan_table.py; the loader hook reads counterfactual bundles
only when `cf_table` is set (default off: the AFFO-20 / S2-2 paths are unchanged)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from affordance_vla.plan.rc365_plan import PLAN_DIM, PlanEvent, episode_plans
from affordance_vla.training import rc365_plan_hooks as hooks
from affordance_vla.training.category_plan_table import EVENT_KEYS, OBS_FRAME_Z_M, table_arrays, write_row
from affordance_vla.training.rc365_plan_data import PlanTable

ROOT = Path(__file__).resolve().parents[2]


def _label(steps: int = 30, event_step: int = 20, kind: str = "grasp") -> dict:
    rng = np.random.default_rng(0)
    rel = np.cumsum(rng.normal(0, 0.01, (steps, 3)), axis=0)
    # the label is in the base body's frame, 0.70 m below the observation's (`rel`'s): see category_plan_table.OBS_FRAME_Z_M
    return {"kind": np.array(kind), "contact": rel[event_step] + 0.01 + np.array([0.0, 0.0, OBS_FRAME_Z_M]), "approach": np.array([0.0, 0.0, -1.0]),
            "closing": np.array([1.0, 0.0, 0.0]), "motion": np.zeros(3), "turn": np.zeros(3),
            "event_step": np.int64(event_step), "rel": rel, "gripper": np.where(np.arange(steps) > event_step, 1.0, -1.0)}


def test_row_equals_build_plan_table_rule():
    label = _label()
    row = table_arrays(label)
    contact = label["contact"] - np.array([0.0, 0.0, OBS_FRAME_Z_M])
    event = PlanEvent("grasp", contact, label["approach"], label["closing"], label["motion"], label["turn"])
    assert row["plans"].shape == (30, PLAN_DIM)
    np.testing.assert_allclose(row["contact"], label["rel"][20] + 0.01, atol=1e-9)  # in the frame of `rel`
    np.testing.assert_array_equal(row["plans"], episode_plans(event, 20, label["rel"]))
    assert not row["plans"][21:].any() and row["plans"][20].any()


def test_row_rejects_bad_labels():
    with pytest.raises(KeyError):
        table_arrays({"kind": "grasp"})
    with pytest.raises(ValueError):
        table_arrays({**_label(), "event_step": np.int64(99)})
    with pytest.raises(ValueError):
        table_arrays(_label(kind="push"))


def test_written_row_loads_through_the_plan_table(tmp_path):
    source = tmp_path / "category_event.npz"
    np.savez(source, **{**_label(), "extra_per_step": np.zeros(30)})
    write_row(source, tmp_path / "plans" / "CoffeeSetupMug" / "episode_000003.npz")
    table = PlanTable(tmp_path / "plans", ["CoffeeSetupMug"])
    assert table.has("CoffeeSetupMug", 3) and set(EVENT_KEYS) >= {"kind", "rel"}
    choice = table.choose("CoffeeSetupMug", 3, 5, np.zeros((16, 12)), np.random.default_rng(0), p_moved=0.0)
    assert choice.kind == "demo" and choice.plan.any()


def test_hook_state_reads_cf_bundles_only_when_asked(tmp_path, monkeypatch):
    np.savez(tmp_path / "plans_cf_row.npz", **table_arrays(_label()))
    cf_root = tmp_path / "cf"
    (cf_root / "OpenDrawer").mkdir(parents=True)
    (cf_root / "OpenDrawer" / "episode_000000.npz").write_bytes((tmp_path / "plans_cf_row.npz").read_bytes())
    monkeypatch.setattr(hooks, "load_cameras", lambda: {})
    human = tmp_path / "human"
    (human / "OpenDrawer").mkdir(parents=True)
    dataset = SimpleNamespace(dataset_path=Path("/x/category_cf/OpenDrawer/lerobot"))
    off = hooks._load_state(dataset, {"table": str(human)})
    assert off["task"] == "" and not off["table"].episodes  # default: a category_cf path is no human folder
    on = hooks._load_state(dataset, {"table": str(human), "cf_table": str(cf_root)})
    assert on["task"] == "OpenDrawer" and on["table"].has("OpenDrawer", 0)


def test_registry_s5_1_keeps_the_affo20_entries_and_adds_the_two_bundles():
    def mix(path, name):
        spec = importlib.util.spec_from_file_location("m", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.DATASET_NAMED_MIXTURES[name]

    base = mix(ROOT / "configs/rc365/data_registry_affo20/data_config.py", "affo20_rc365_plan_8tasks")
    new = mix(ROOT / "configs/rc365/data_registry_s5_1/data_config.py", "s5_1_kgt_8tasks")
    assert [e for e in new if not e[0].startswith("category_cf")] == base
    cf = [e for e in new if e[0].startswith("category_cf")]
    assert sorted(p for p, _, _ in cf) == ["category_cf/CoffeeSetupMug/lerobot", "category_cf/OpenDrawer/lerobot"]
    assert all(w == 1.5 for _, w, _ in cf) and not any("/target/" in p for p, _, _ in new)
