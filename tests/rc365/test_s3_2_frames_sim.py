"""AFFO-60 (S3-2), in the simulator: the oracle's own truth, written as a record in the heads' frame and sent through
the record -> plan conversion, gives AFFO-20's oracle plan. A record's closing line is perpendicular to its
approach (the oracle's task means are not quite), so the approach is made perpendicular first; everything else
must be equal to the oracle's 21 numbers, and the approach slice to the same vector computed without any frame
change. Needs the RoboCasa365 environment and the plan statistics on the NAS; skipped without them."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("robocasa")
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
STATS = W / "runs/rc365_plan/plan_stats_v2.json"
pytestmark = pytest.mark.skipif(not STATS.exists(), reason="plan statistics not available")

from affordance_vla.affordance import geometry as geo  # noqa: E402
from affordance_vla.affordance.record import Grasp, Part, Record  # noqa: E402
from affordance_vla.plan.rc365_map_plan import (  # noqa: E402
    Framed,
    map_plan_from_record,
    plan_from_map,
    q7_pose,
    s2_1_pose,
)
from affordance_vla.plan.rc365_plan import SLICES, PlanEvent, plan_vector  # noqa: E402
from affordance_vla.sim.rc365_afford_labels import base_pose  # noqa: E402
from affordance_vla.sim.rc365_eval import make_env  # noqa: E402
from affordance_vla.sim.rc365_plan_oracle import PlanOracle, inner_env  # noqa: E402
from affordance_vla.sim.rc365_policy_io import episode_seed  # noqa: E402
from affordance_vla.viz.framed import Q7_FRAME, S2_1_FRAME  # noqa: E402


@pytest.mark.parametrize("task", ["OpenDrawer", "TurnOffStove", "PickPlaceCounterToCabinet"])
def test_a_true_record_gives_the_oracle_plan(task):
    seed = episode_seed(1234, task, 0)
    env = make_env(task, "A")
    try:
        obs, _ = env.reset(seed=seed)
        oracle = PlanOracle(json.loads(STATS.read_text()), task, "true")
        oracle.reset(env, seed, obs)
        oracle_plan = oracle.plan(obs)
        truth = oracle._event(obs)
        s21, q7 = s2_1_pose(*base_pose(inner_env(env))), q7_pose(obs)
        assert s21.frame == S2_1_FRAME and q7.frame == Q7_FRAME and not np.allclose(s21.t, q7.t)  # two different frames

        def in_heads_frame(v, direction):
            return s21.from_world(q7.to_world(Framed(Q7_FRAME, np.asarray(v), direction))).xyz.tolist()

        approach = geo.orthogonal_to(truth.approach, truth.closing)
        grasp = Grasp(
            "g0",
            "x",
            in_heads_frame(truth.contact, False),
            in_heads_frame(approach, True),
            in_heads_frame(truth.closing, True),
            0.0,
            0.0,
        )
        record = Record(
            Part("p", "x", "base", "estimate", 1.0, ""),
            [grasp],
            None,
            selected="g0",
            meta={"frame_tag": S2_1_FRAME},
            frame="base",
        )
        rel = np.asarray(obs["state.end_effector_position_relative"], float)
        plan = plan_from_map(map_plan_from_record(record, s21), obs, truth, rel)
        direct = plan_vector(
            PlanEvent(truth.kind, truth.contact, approach, truth.closing, truth.motion, truth.turn), rel
        )
        assert np.allclose(plan, direct, atol=1e-5), np.abs(plan - direct).max()
        same = np.ones(21, bool)
        same[SLICES["approach"]] = False
        assert np.allclose(
            plan[same], oracle_plan[same], atol=1e-5
        )  # contact, closing, motion, turn, kind: the oracle's
        assert np.allclose(np.asarray(oracle.contact_world_now), map_plan_from_record(record, s21).contact, atol=1e-6)
    finally:
        env.close()
