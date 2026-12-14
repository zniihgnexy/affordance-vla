"""Plan vector layout and the counterfactual rewriting of RoboCasa365 samples (AFFO-20)."""
import numpy as np
import pytest

from affordance_vla.plan.rc365_plan import (
    MOTION_SCALE_M,
    PLAN_DIM,
    PlanEvent,
    episode_plans,
    no_plan,
    plan_contact,
    plan_vector,
    quat_to_mat,
)
from affordance_vla.training.rc365_plan_samples import EpisodePlan, chunk_path, close_step, moved_chunk, shifted_contact

STEPS, EVENT, HORIZON = 60, 40, 16


def make_episode(kind: str = "grasp") -> EpisodePlan:
    """A straight approach from (0.2, 0, 0.3) to a contact 0.3 m away, at constant speed, then standing still."""
    start, contact = np.array([0.2, 0.0, 0.3]), np.array([0.5, 0.0, 0.3])
    fraction = np.clip(np.arange(STEPS) / EVENT, 0.0, 1.0)[:, None]
    rel = start + fraction * (contact - start)
    gripper = np.where(np.arange(STEPS) >= EVENT - 3, 1.0, -1.0)
    event = PlanEvent(kind, contact, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.zeros(3), np.zeros(3))
    return EpisodePlan(event, EVENT, rel, gripper, episode_plans(event, EVENT, rel))


def demo_chunk(episode: EpisodePlan, step: int) -> np.ndarray:
    chunk = np.zeros((HORIZON, 12), dtype=np.float32)
    after = np.vstack([episode.rel[step:step + HORIZON], episode.rel[-1:]])[: HORIZON + 1]
    chunk[:, :3] = np.diff(after, axis=0)[:HORIZON] / MOTION_SCALE_M
    chunk[:, 6] = episode.gripper[step:step + HORIZON]
    return chunk


def test_plan_vector_has_documented_layout_and_inverts():
    event = make_episode().event
    gripper = np.array([0.1, 0.05, 0.25])
    plan = plan_vector(event, gripper)
    assert plan.shape == (PLAN_DIM,)
    assert plan[18:21].tolist() == [1.0, 0.0, 0.0]  # grasp
    assert np.allclose(plan_contact(plan, gripper), event.contact, atol=1e-6)
    assert plan_contact(no_plan(), gripper) is None


def test_plan_is_zero_after_the_event():
    episode = make_episode()
    assert episode.plans[EVENT].any() and not episode.plans[EVENT + 1:].any()


def test_quaternion_identity_and_yaw():
    assert np.allclose(quat_to_mat([0, 0, 0, 1]), np.eye(3))
    assert np.allclose(quat_to_mat([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]) @ [1, 0, 0], [0, 1, 0])


def test_close_step_is_the_last_flip_before_the_event():
    assert close_step(make_episode().gripper, EVENT) == EVENT - 3
    assert close_step(np.full(10, -1.0), 9) is None


def test_unchanged_contact_keeps_the_demonstrated_translation():
    episode, step = make_episode(), 25
    chunk = demo_chunk(episode, step)
    out, _ = moved_chunk(episode, step, chunk, episode.event.contact)
    assert np.allclose(out[:, :3], chunk[:, :3], atol=1e-4)


def test_rewritten_path_ends_on_the_new_contact():
    episode, step = make_episode(), 30  # 0.075 m from the contact: the moved path is reached within the chunk
    new = episode.event.contact + np.array([0.0, 0.06, 0.03])
    out, valid = moved_chunk(episode, step, demo_chunk(episode, step), new)
    path = chunk_path(episode.rel[step], out)
    arrival = int(np.argmax(valid[:, 3] == False)) or HORIZON  # noqa: E712 - first step that starts after the arrival
    assert np.linalg.norm(path[arrival + 1] - new) < 0.01
    assert not valid[arrival:, 3:6].any()  # rotation is not supervised after the arrival


def test_grasp_gets_a_close_command_and_part_touch_masks_the_gripper():
    episode, step = make_episode(), 30
    new = episode.event.contact + np.array([0.0, 0.05, 0.0])
    out, valid = moved_chunk(episode, step, demo_chunk(episode, step), new)
    assert out[-1, 6] == 1.0 and valid[:, 6].all()
    part = make_episode("slide")
    _, part_valid = moved_chunk(part, step, demo_chunk(part, step), new)
    assert not part_valid[:, 6].any()


def test_steps_at_the_contact_are_left_alone():
    episode = make_episode()
    assert moved_chunk(episode, EVENT, demo_chunk(episode, 30), episode.event.contact + 0.05) is None
    assert moved_chunk(episode, EVENT - 3, demo_chunk(episode, 30), episode.event.contact + 0.05) is None


@pytest.mark.parametrize("seed", range(5))
def test_shift_is_within_range_and_above_the_floor(seed):
    contact = np.array([0.5, 0.0, 0.3])
    moved = shifted_contact(np.random.default_rng(seed), contact, floor_z=0.28)
    assert 0.05 - 1e-9 <= np.linalg.norm(moved - contact) <= 0.12 + 0.03 and moved[2] >= 0.28
