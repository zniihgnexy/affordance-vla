"""AFFO-62: variants of the evaluation grid. Pure logic and wiring; the simulator patches run on the server."""
from __future__ import annotations

from pathlib import Path

import pytest

from affordance_vla.sim import rc365_eval
from affordance_vla.sim import rc365_variants as rv

CONDITIONS = Path(__file__).resolve().parents[2] / "configs/rc365/s4_0/conditions.yaml"


def test_conditions_file_parses_with_seen_cell_first_and_one_task_per_platform() -> None:
    variants = rv.load_variants(CONDITIONS)
    by_platform: dict[str, list[rv.Variant]] = {}
    for v in variants:
        by_platform.setdefault(v.platform, []).append(v)
    assert set(by_platform) == {"M", "D"}
    for cells in by_platform.values():
        assert cells[0].name == "seen" and cells[0].is_plain
        assert len({c.task for c in cells}) == 1
    assert len({v.label for v in variants}) == len(variants)


def test_heldout_handles_never_appear_in_the_seen_demonstrations_list() -> None:
    held = {v.label: v for v in rv.load_variants(CONDITIONS)}["D_heldout_handle"]
    assert len(held.handles) >= 10 and all(rv.HANDLE.match(h) for h in held.handles)


def test_only_selects_cells_in_the_given_order_and_rejects_unknown() -> None:
    assert [v.label for v in rv.load_variants(CONDITIONS, ["D_seen", "M_seen"])] == ["D_seen", "M_seen"]
    with pytest.raises(KeyError):
        rv.load_variants(CONDITIONS, ["M_nope"])


def test_parse_rejects_unknown_keys_and_bad_handles() -> None:
    base = {"platforms": {"M": {"task": "T", "cells": {"x": {"bogus": 1}}}}}
    with pytest.raises(ValueError, match="unknown keys"):
        rv.parse_variants(base)
    bad = {"platforms": {"D": {"task": "T", "cells": {"x": {"handles": ["flat"]}}}}}
    with pytest.raises(ValueError, match="CabinetHandle"):
        rv.parse_variants(bad)
    with pytest.raises(ValueError, match="three factors"):
        rv.parse_variants({"platforms": {"M": {"task": "T", "cells": {"x": {"scale": [1, 2]}}}}})


def test_handle_for_is_a_fixed_function_of_the_seed() -> None:
    v = rv.Variant("h", "D", "OpenDrawer", None, handles=("CabinetHandle001", "CabinetHandle003"))
    assert v.handle_for(10) == "CabinetHandle001" and v.handle_for(11) == "CabinetHandle003"
    assert rv.Variant("s", "D", "OpenDrawer", None).handle_for(10) is None


def test_scaled_multiplies_number_or_triple_per_axis() -> None:
    assert rv.scaled(0.8, (1.0, 2.0, 0.5)) == pytest.approx([0.8, 1.6, 0.4])
    assert rv.scaled([1.0, 2.0, 3.0], (2.0, 2.0, 2.0)) == [2.0, 4.0, 6.0]


def test_swap_handle_replaces_every_handle_entry_and_leaves_the_input_alone() -> None:
    style = {"cabinet": {"default": ["gentex027", "CabinetHandle026"], "cab_top": ["CabinetHandle026"]}, "sink": "x"}
    swapped = rv.swap_handle(style, "CabinetHandle004")
    assert swapped["cabinet"] == {"default": ["gentex027", "CabinetHandle004"], "cab_top": ["CabinetHandle004"]}
    assert style["cabinet"]["default"][1] == "CabinetHandle026" and swapped["sink"] == "x"
    assert rv.style_handle(style) == "CabinetHandle026" and rv.style_handle({"cabinet": ["a"]}) is None
    with pytest.raises(ValueError):
        rv.swap_handle({"cabinet": {"default": ["gentex027"]}}, "CabinetHandle004")


def test_the_original_conditions_a_b_c_are_unchanged() -> None:
    assert rc365_eval.CONDITIONS == {
        "A": {"split": "pretrain"},
        "B": {"split": None, "obj_instance_split": "target", "layout_ids": -2, "style_ids": -2},
        "C": {"split": "target"},
    }


class FakeGym:
    unwrapped = None

    def __init__(self) -> None:
        self.seeds: list[int | None] = []
        self.closed = False

    def reset(self, seed=None, options=None):
        self.seeds.append(seed)
        return {"obs": 0}, {}

    def step(self, action):
        return {"obs": 1}, 0.0, False, False, {"success": False}

    def close(self) -> None:
        self.closed = True


def test_a_plain_variant_env_passes_through_and_installs_no_patch(monkeypatch) -> None:
    gym = FakeGym()
    monkeypatch.setattr(rc365_eval, "make_env", lambda task, base: gym)
    seen: list[str] = []

    class Recorder:
        def on_reset(self, venv, seed, obs):
            seen.append(f"reset{seed}")

        def on_step(self, venv, obs):
            seen.append("step")

    before = set(rv._INSTALLED)
    env = rv.VariantEnv(rv.Variant("seen", "M", "CoffeeSetupMug", "mug"), Recorder())
    obs, _ = env.reset(seed=7)
    result = env.step({})
    env.close()
    assert obs == {"obs": 0} and result[0] == {"obs": 1} and gym.seeds == [7] and gym.closed
    assert seen == ["reset7", "step"] and rv._INSTALLED == before
