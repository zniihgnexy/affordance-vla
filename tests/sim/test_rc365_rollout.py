import json

import numpy as np
import pytest

from affordance_vla.sim import rc365_rollout as ro
from affordance_vla.sim import rc365_rollout_draw as rdraw
from affordance_vla.sim.rc365_rollout_fake import plan_event, plan_vector, shifted

YAW90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # base turned 90 degrees about z


def _query(step, plan, world):
    return dict(step=step, plan=list(plan), contact=None, contact_world=None if world is None else list(world))


def _plan(kind="slide", contact_b=(0.5, 0.0, 0.2), gripper_b=(0.2, 0.0, 0.2)):
    return plan_vector(kind, np.array(contact_b), np.array(gripper_b), approach=[1, 0, 0], closing=[0, 1, 0],
                       motion=[0, 0, 1], turn=[0, 0, 0])


def _folder(root, name, info, actions=None):
    folder = root / "run_x" / "states" / name
    folder.mkdir(parents=True)
    (folder / "episode.json").write_text(json.dumps(info))
    if actions is not None:
        np.save(folder / "actions.npy", actions)
    return folder


def test_plan_vector_has_the_documented_layout():
    plan = _plan()
    assert plan.shape == (21,)
    assert np.allclose(plan[rdraw.PLAN_SLICES["reach_far"]], [3.0, 0.0, 0.0])  # (0.5 - 0.2) m / 10 cm
    assert np.allclose(plan[rdraw.PLAN_SLICES["kind"]], [0, 1, 0])
    assert np.allclose(plan[rdraw.PLAN_SLICES["approach"]], [1, 0, 0])


def test_overlay_turns_base_frame_vectors_into_world_vectors():
    plan = _plan()
    world_contact = [2.0, 1.0, 0.8]
    overlay = rdraw.overlay_at([_query(0, plan, world_contact)], 3, np.zeros(3), YAW90)
    assert np.allclose(overlay.contact, world_contact)
    assert np.allclose(overlay.approach, [0, 1, 0])  # base x axis is the world y axis
    colours = {m.rgba for m in overlay.markers}
    assert colours == {rdraw.GREEN}  # a true plan: one green dot, nothing moved


def test_a_moved_plan_draws_both_contacts_and_the_offset():
    shift = np.array([0.1, 0.0, 0.0])  # base frame
    given = np.array([2.0, 1.0, 0.8])
    overlay = rdraw.overlay_at([_query(0, _plan(), given)], 0, shift, YAW90)
    positions = {m.rgba: m.position for m in overlay.markers}
    assert np.allclose(positions[rdraw.RED], given)
    assert np.allclose(positions[rdraw.GREEN], given - YAW90 @ shift)  # the true contact: the given one less the shift
    assert any(line.rgba == rdraw.GREY for line in overlay.lines)


def test_nothing_is_drawn_before_the_first_query_or_after_the_plan_ended():
    queries = [_query(8, _plan(), [1, 1, 1]), _query(16, np.zeros(21), None)]
    assert rdraw.overlay_at(queries, 4, np.zeros(3), np.eye(3)).contact is None  # before any query
    assert rdraw.overlay_at(queries, 8, np.zeros(3), np.eye(3)).contact is not None
    assert rdraw.overlay_at(queries, 20, np.zeros(3), np.eye(3)).markers == ()  # the plan is none after the event


def test_find_and_list_rollouts_and_select(tmp_path):
    info = dict(success=True, steps=100, plan_queries=[_query(0, _plan("hinge"), [1, 1, 1])])
    _folder(tmp_path, "OpenDrawer_A_true_000", info)
    _folder(tmp_path, "OpenDrawer_A_moved_000", dict(info, success=False))
    _folder(tmp_path, "not_a_rollout_name", info)
    found = ro.find_rollouts(tmp_path)
    assert [(r.task, r.given, r.index, r.plan_kind) for r in found] == [
        ("OpenDrawer", "moved", 0, "hinge"), ("OpenDrawer", "true", 0, "hinge")]
    assert ro.find_rollouts(tmp_path / "run_x" / "states") == found  # the states folder itself works too
    table = ro.table(found)
    assert "failure" in table and "success" in table
    assert ro.select(found, "OpenDrawer", 0, "moved", None).info["success"] is False
    with pytest.raises(SystemExit, match="2 rollouts"):
        ro.select(found, "OpenDrawer", 0, None, None)  # both plans recorded: the caller must choose
    with pytest.raises(SystemExit, match="0 rollouts"):
        ro.select(found, "OpenCabinet", 0, None, None)


def test_narration_orders_queries_gripper_events_and_success(tmp_path):
    info = dict(first_success_step=9, given="true", plan_queries=[
        _query(0, _plan(), [1.0, 2.0, 0.5]), _query(4, np.zeros(21), None)])
    rollout = ro.Rollout(tmp_path, "run", "OpenDrawer", "A", "true", 0, info)
    actions = np.zeros((10, 12), np.float32)
    actions[3:6, ro.CLOSE] = 1.0  # the gripper closes at step 3 and opens at step 6
    events = ro.narration(rollout, actions)
    assert [step for step, _ in events] == [0, 3, 4, 6, 9]
    texts = [text for _, text in events]
    assert "30 cm from the gripper" in texts[0]  # |reach_far| = 3 -> 30 cm
    assert texts[1] == "gripper closes" and texts[3] == "gripper opens"
    assert "no plan any more" in texts[2] and "success" in texts[4]


def test_a_fake_rollout_is_marked_in_the_summary(tmp_path):
    rollout = ro.Rollout(tmp_path, "run", "OpenDrawer", "A", "moved", 0,
                         dict(success=True, steps=5, plan=dict(given="moved", shift=[0.1, 0, 0]), fake="no policy ran"))
    text = "\n".join(ro.summary_lines(rollout))
    assert "moved 10 cm from the true contact" in text and "[FAKE] no policy ran" in text


def test_shifted_has_the_requested_length():
    for seed in range(5):
        assert np.linalg.norm(shifted(np.random.default_rng(seed), 0.10)) == pytest.approx(0.10)


def test_plan_event_of_a_grasp_has_no_motion():
    result = dict(events=[dict(kind="object", step=40, grasp_centre=[1.0, 2.0, 3.0],
                               ee_rot=np.eye(3).ravel().tolist())])
    event = plan_event(result)
    assert event["kind"] == "grasp" and event["step"] == 40
    assert np.allclose(event["contact"], [1, 2, 3]) and not event["motion"].any()
    assert np.allclose(event["approach"], [0, 0, 1]) and np.allclose(event["closing"], [1, 0, 0])
