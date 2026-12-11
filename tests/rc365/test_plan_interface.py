"""Route A interface (zero at start, adds what it should) and the sample hook (AFFO-20)."""
import numpy as np
import pytest
import torch
from PIL import Image

from affordance_vla.heads.rc365_plan_interface import PlanInterface, add_plan, attach_interface, examples_plan
from affordance_vla.plan.rc365_plan import PLAN_DIM, PlanEvent, episode_plans
from affordance_vla.sim.rc365_plan_draw import load_cameras
from affordance_vla.training.rc365_plan_data import PlanTable
from affordance_vla.training.rc365_plan_hooks import CAMERA_KEYS, apply_plan
from affordance_vla.training.rc365_plan_samples import EpisodePlan

HIDDEN = 32


def test_interface_is_zero_at_initialisation():
    out = PlanInterface(HIDDEN)(torch.randn(4, PLAN_DIM))
    assert out.shape == (4, 1, HIDDEN) and torch.count_nonzero(out) == 0


def test_add_plan_leaves_queries_unchanged_at_start_and_without_plan():
    queries = torch.randn(4, 16, HIDDEN)
    interface = PlanInterface(HIDDEN)
    assert torch.equal(add_plan(queries, interface, torch.randn(4, PLAN_DIM)), queries)
    assert add_plan(queries, None, torch.randn(4, PLAN_DIM)) is queries
    assert add_plan(queries, interface, None) is queries


def test_add_plan_adds_the_same_vector_to_every_query_once_trained():
    interface = PlanInterface(HIDDEN)
    torch.nn.init.constant_(interface.net[-1].bias, 0.5)
    out = add_plan(torch.zeros(2, 16, HIDDEN), interface, torch.zeros(2, PLAN_DIM))
    assert torch.allclose(out, torch.full_like(out, 0.5))


class TinyOFT(torch.nn.Module):
    """Same three entry points as starVLA's QwenOFT, nothing else."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(HIDDEN, 3)

    def _gather_action_token_embeddings(self, hidden):
        return hidden

    def forward(self, examples=None):
        return self.head(self._gather_action_token_embeddings(torch.ones(len(examples), 16, HIDDEN)))

    def predict_action(self, examples=None):
        return self.forward(examples)


def test_attached_model_matches_the_base_until_the_interface_is_trained():
    model = TinyOFT()
    examples = [{"plan": np.ones(PLAN_DIM, dtype=np.float32)}] * 2
    before = model(examples).detach().clone()
    attach_interface(model, HIDDEN)
    assert torch.equal(model(examples), before) and torch.equal(model.predict_action(examples), before)
    torch.nn.init.constant_(model.plan_interface.net[-1].bias, 1.0)
    assert not torch.equal(model(examples), before)
    assert torch.equal(model([{}] * 2), before)  # examples without a plan: the base output


def test_examples_plan_is_none_without_plan_entries():
    assert examples_plan([{"a": 1}], torch.device("cpu")) is None


def make_table(task="OpenDrawer", episode=0) -> PlanTable:
    rel = np.stack([np.linspace(0.2, 0.5, 60), np.zeros(60), np.full(60, 0.3)], axis=1)
    x, y = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    event = PlanEvent("slide", rel[40], x, y, x, np.zeros(3))
    table = PlanTable.__new__(PlanTable)
    table.episodes = {(task, episode): EpisodePlan(event, 40, rel, np.full(60, -1.0), episode_plans(event, 40, rel))}
    table.by_task = {task: [episode]}
    return table


def make_sample() -> dict:
    return {"action": np.zeros((16, 12), dtype=np.float16), "lang": "x",
            "image": [Image.new("RGB", (224, 224), (90, 90, 90)) for _ in CAMERA_KEYS]}


@pytest.mark.parametrize("mode", ["A", "D"])
def test_unlabelled_sample_is_not_touched(mode):
    sample = make_sample()
    rng, cameras = np.random.default_rng(0), load_cameras()
    out = apply_plan(sample, make_table(), mode, "OpenDrawer", 5, 10, rng, 1.0, 0.0, cameras)
    assert out["plan_kind"] == "none" and out["action_mask"].all()
    assert np.array_equal(out["action"], sample["action"])
    assert ("plan" not in out and out["image"] == sample["image"]) or not np.any(out["plan"])


def test_mode_a_gives_the_vector_and_mode_d_draws_on_the_two_agent_views_only():
    sample, table, cameras = make_sample(), make_table(), load_cameras()
    a = apply_plan(sample, table, "A", "OpenDrawer", 0, 10, np.random.default_rng(0), 0.0, 0.0, cameras)
    assert a["plan"].shape == (PLAN_DIM,) and a["plan"].any() and a["plan_kind"] == "demo"
    d = apply_plan(sample, table, "D", "OpenDrawer", 0, 10, np.random.default_rng(0), 0.0, 0.0, cameras)
    changed = [np.any(np.asarray(x) != np.asarray(y)) for x, y in zip(d["image"], sample["image"])]
    assert "plan" not in d and changed[2] is np.False_ or not changed[2]
    assert any(changed[:2]) and not changed[2]


def test_moved_plan_rewrites_the_actions_and_masks_rotation_after_arrival():
    sample, table = make_sample(), make_table()
    out = apply_plan(sample, table, "A", "OpenDrawer", 0, 30, np.random.default_rng(1), 1.0, 0.0, load_cameras())
    assert out["plan_kind"] == "shift" and np.any(out["action"][:, :3] != 0) and not out["action_mask"].all()
