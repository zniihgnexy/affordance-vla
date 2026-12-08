"""Q7 snapshot edits (AFFO-53)."""
import numpy as np
import pytest

from affordance_vla.analysis.q7_snapshots import (
    LABEL_DIMS,
    build_edit,
    control_contact,
    pick_alternate,
    usable_steps,
    workspace_box,
)
from affordance_vla.plan.rc365_plan import PLAN_DIM, SLICES, PlanEvent, episode_plans, plan_vector
from affordance_vla.training.rc365_plan_samples import EpisodePlan, chunk_path


def episode(n=60, event_step=50) -> EpisodePlan:
    """A demonstrated straight approach along +x to a contact 0.4 m away, then standing still."""
    rel = np.zeros((n, 3))
    rel[:, 0] = np.minimum(np.arange(n), event_step) * 0.4 / event_step
    contact = rel[event_step].copy()
    axis = np.eye(3)
    event = PlanEvent("slide", contact, axis[0], axis[1], axis[2], np.zeros(3))
    return EpisodePlan(event, event_step, rel, -np.ones(n), episode_plans(event, event_step, rel))


def demo_chunk(ep: EpisodePlan, step: int, scale=0.0108) -> np.ndarray:
    chunk = np.zeros((16, 12), dtype=np.float32)
    for k in range(16):
        a, b = ep.rel[min(step + k, len(ep.rel) - 1)], ep.rel[min(step + k + 1, len(ep.rel) - 1)]
        chunk[k, :3] = np.clip((b - a) / scale, -1, 1)
    chunk[:, 6] = -1
    return chunk


def test_usable_steps_keep_only_steps_with_path_left():
    ep = episode()
    assert usable_steps(ep, [0.3, 0.6], 0.06) == [15, 30]
    assert usable_steps(ep, [0.3, 0.98], 0.06) == [15]  # 98 % of the way: less than 6 cm of path left


def test_control_has_the_requested_size_and_stays_above_the_floor():
    rng = np.random.default_rng(0)
    contact = np.array([0.4, 0.0, 0.05])
    for _ in range(40):
        moved = control_contact(rng, contact, 0.15, floor_z=0.0)
        assert moved[2] >= 0.0
        assert np.linalg.norm(moved - contact) == pytest.approx(0.15, abs=1e-9)


def test_edit_changes_only_the_reach_slots_and_labels_a_path_to_the_new_contact():
    ep, step = episode(), 20
    chunk = demo_chunk(ep, step)
    new = ep.event.contact + np.array([0.0, 0.10, 0.0])
    edit = build_edit(ep, step, chunk, new)
    assert edit is not None and edit.plan.shape == (PLAN_DIM,)
    assert edit.size_m == pytest.approx(0.10)
    same = ep.plans[step]
    changed = np.flatnonzero(~np.isclose(edit.plan, same))
    assert changed.max() < SLICES["approach"].start  # only reach_far and reach_near
    assert np.allclose(edit.plan, plan_vector(ep.event.moved(new), ep.rel[step]))
    assert not edit.mask[:, LABEL_DIMS:].any()
    # the labelled path now bends towards +y: the change in y translation is positive over the valid steps
    assert edit.label_change[edit.mask[:, 1], 1].sum() > 0
    moved = chunk_path(ep.rel[step], chunk + edit.label_change)
    assert moved[-1, 1] > chunk_path(ep.rel[step], chunk)[-1, 1]


def test_no_edit_on_the_event_itself():
    ep = episode()
    assert build_edit(ep, ep.event_step, demo_chunk(ep, ep.event_step), ep.event.contact + 0.1) is None


def test_pick_alternate_takes_the_nearest_valid_candidate_in_range():
    true = np.zeros(3)
    cands = [{"contact": [0.05, 0, 0], "visible": True, "inside": True},   # too close
             {"contact": [0.12, 0, 0], "visible": False, "inside": True},  # not in a camera
             {"contact": [0.20, 0, 0], "visible": True, "inside": True},
             {"contact": [0.15, 0, 0], "visible": True, "inside": True},
             {"contact": [0.60, 0, 0], "visible": True, "inside": True}]   # too far
    chosen = pick_alternate(true, cands, 0.08, 0.30)
    assert chosen["contact"] == [0.15, 0, 0] and chosen["distance_m"] == pytest.approx(0.15)
    assert pick_alternate(true, cands[:2], 0.08, 0.30) is None


def test_workspace_box_is_widened_by_the_margin():
    paths = [np.random.default_rng(0).uniform(0, 1, size=(500, 3))]
    lo, hi = workspace_box(paths, 0.05)
    assert (lo < 0.02).all() and (hi > 0.98).all()
