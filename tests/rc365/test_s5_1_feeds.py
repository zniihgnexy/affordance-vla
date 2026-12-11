"""AFFO-66 (S5-1): the category feeds only override hooks; the defaults are what AFFO-20 / AFFO-60 did before."""
from types import SimpleNamespace

import pytest

from affordance_vla.sim import rc365_plan_feed_cat as cat_feed
from affordance_vla.sim.rc365_plan_feed import PlanFeed
from affordance_vla.sim.rc365_plan_feed_pred import PredictedPlanFeed
from affordance_vla.sim.rc365_plan_oracle import PlanOracle

STATS = {"OpenDrawer": {"kind": "part", "categories": {}}}


def test_plan_feed_default_oracle_is_the_plan_oracle():
    feed = PlanFeed(STATS, "OpenDrawer", "F", "true", 0.1)
    assert type(feed.oracle) is PlanOracle and not feed.record_pose


def test_predicted_feed_default_file_name_is_task_and_seed():
    fake = SimpleNamespace(oracle=SimpleNamespace(task="CoffeeSetupMug"))
    assert PredictedPlanFeed._pred_name(fake, 4001) == "CoffeeSetupMug_4001.json"
    assert cat_feed.CategoryPredictedFeed._pred_name(SimpleNamespace(cell="M_tall_thin"), 4001) == "M_tall_thin_4001.json"


def test_category_feeds_use_the_category_oracle():
    models = {"mug_handle": object(), "drawer_handle": object()}
    feed = cat_feed.CategoryPlanFeed(models, "CoffeeSetupMug", "none")
    assert isinstance(feed.oracle, cat_feed.CategoryOracle) and feed.mode == "none" and feed.oracle.record_pose
    pred = cat_feed.CategoryPredictedFeed(models, "OpenDrawer", "F", "/nonexistent", "D_seen")
    assert isinstance(pred.oracle, cat_feed.CategoryOracle) and pred.cell == "D_seen" and pred.oracle.is_part


def test_category_oracle_only_for_the_two_labelled_tasks():
    with pytest.raises(ValueError):
        cat_feed.CategoryOracle({"mug_handle": object(), "drawer_handle": object()}, "TurnOffStove")
