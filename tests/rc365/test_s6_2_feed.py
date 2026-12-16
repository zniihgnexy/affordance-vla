"""AFFO-83 (S6-2): the feed hook. Default feeds send what they sent before; an edit feed sends the edited vector and logs both."""
import numpy as np

from affordance_vla.plan.rc365_plan import SLICES, no_plan
from affordance_vla.sim import rc365_plan_feed as pf
from affordance_vla.sim import rc365_plan_feed_cat as cat_feed

PLAN = np.concatenate([np.zeros(6), [0.6, 0, -0.8], [0.0, 1.0, 0.0], np.zeros(6), [1.0, 0, 0]]).astype(np.float32)
OBS = {"state.base_rotation": np.array([0, 0, 0, 1.0])}


class _Oracle:
    contact_now, contact_world_now = np.zeros(3), np.ones(3)

    def plan(self, obs):
        return PLAN


def _feed(cls, edit=None):
    feed = cls.__new__(cls)
    feed.oracle, feed.mode, feed.cameras, feed.queries, feed.edit = _Oracle(), "F", None, [], edit
    return feed


def test_plain_feed_sends_the_oracle_plan_and_logs_it_alone(monkeypatch):
    sent = {}
    monkeypatch.setattr(pf, "build_example", lambda obs, plan=None, plan_mode=None, cameras=None: sent.update(plan=plan) or {})
    feed = _feed(pf.PlanFeed)
    feed.example(OBS, 0)
    assert np.array_equal(sent["plan"], PLAN) and feed.queries[0]["plan"] == PLAN.tolist() and "plan_unedited" not in feed.queries[0]


def test_edit_feed_sends_the_edited_plan_and_logs_both(monkeypatch):
    sent = {}
    monkeypatch.setattr(pf, "build_example", lambda obs, plan=None, plan_mode=None, cameras=None: sent.update(plan=plan) or {})
    feed = _feed(cat_feed.CategoryPlanFeed, "none")
    feed.example(OBS, 4)
    query = feed.queries[0]
    assert query["plan_unedited"] == PLAN.tolist() and query["plan"] == sent["plan"].tolist()
    assert not sent["plan"][SLICES["approach"]].any() and not sent["plan"][SLICES["closing"]].any()
    assert query["edit"] == "none"


def test_edit_feed_leaves_no_plan_alone(monkeypatch):
    monkeypatch.setattr(_Oracle, "plan", lambda self, obs: no_plan())
    monkeypatch.setattr(pf, "build_example", lambda *a, **k: {})
    feed = _feed(cat_feed.CategoryPlanFeed, "wrong")
    feed.example(OBS, 9)
    assert feed.queries[0]["plan"] == no_plan().tolist()


def test_default_feeds_have_no_edit():
    assert pf.PlanFeed.edit is None and cat_feed.CategoryPlanFeed.edit is None


# ---- the config and the client wiring ---------------------------------------------------------------------------------
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from affordance_vla.config import load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_s6_2_config_adds_two_groups_and_leaves_the_others_as_they_were():
    old, new = load_config(ROOT / "configs/rc365/s5_1/eval.yaml"), load_config(ROOT / "configs/rc365/s6_2/eval.yaml")
    assert set(new["groups"]) == {*old["groups"], "K-GT-Dwrong", "K-GT-Dnone"}
    for g in old["groups"]:
        assert new["groups"][g] == old["groups"][g]
    assert {k: v for k, v in new.items() if k not in ("groups", "base")} == {k: v for k, v in old.items() if k != "groups"}
    for g in ("K-GT-Dwrong", "K-GT-Dnone"):  # the same policy, plan input and cells as K-GT
        assert new["groups"][g] == {**old["groups"]["K-GT"], "cells": ["M_seen", "M_tall_thin"]}


def test_client_maps_the_two_groups_to_their_edits_and_nothing_else_is_edited():
    sys.path.insert(0, str(ROOT / "scripts/rc365"))
    client = __import__("s5_1_client")
    assert client.EDITS == {"K-GT-Dwrong": "wrong", "K-GT-Dnone": "none"}
    assert {g for g in client.GROUPS if g not in client.EDITS} == {"C0", "I-GT", "K-GT", "K-Pred", "K-Pred-Reg"}
    models = {"mug_handle": object(), "drawer_handle": object()}
    feeds = {g: client.make_feed(g, models, "CoffeeSetupMug", "M_seen", None) for g in ("K-GT", "K-GT-Dwrong", "K-GT-Dnone")}
    assert [feeds[g].edit for g in feeds] == [None, "wrong", "none"] and all(f.mode == "F" for f in feeds.values())
