"""S2-2 interfaces: FiLM and map token start as the identity, change the action tokens once trained; the plan map."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from affordance_vla.heads.rc365_injection import (
    N_IMAGES,
    FiLMInterface,
    MapTokenInterface,
    attach_injection,
    image_tokens,
    modulate,
)
from affordance_vla.heads.rc365_plan_interface import attach_interface
from affordance_vla.plan.rc365_plan import PLAN_DIM, PlanEvent, plan_vector
from affordance_vla.plan.rc365_plan_map import GRID, cell_centres, plan_map_grids
from affordance_vla.sim.rc365_plan_draw import DRAWN_CAMERAS, load_cameras, project

HIDDEN, IMAGE_TOKEN = 32, 7


def test_film_is_the_identity_at_initialisation_and_scales_once_trained():
    film, queries = FiLMInterface(HIDDEN), torch.randn(3, 16, HIDDEN)
    assert torch.equal(modulate(queries, film, torch.randn(3, PLAN_DIM)), queries)
    torch.nn.init.constant_(film.net[-1].bias[:HIDDEN], 1.0)  # gamma = 1
    torch.nn.init.constant_(film.net[-1].bias[HIDDEN:], 0.5)  # beta = 0.5
    assert torch.allclose(modulate(queries, film, torch.zeros(3, PLAN_DIM)), 2 * queries + 0.5)
    assert modulate(queries, film, None) is queries and modulate(queries, None, torch.zeros(3, PLAN_DIM)) is queries


def make_visual(batch=2):
    return torch.randn(batch, 2, GRID * GRID, HIDDEN)


def test_map_token_residual_is_zero_at_initialisation():
    module, maps = MapTokenInterface(HIDDEN, topk=4), torch.rand(2, 2, GRID * GRID)
    assert torch.count_nonzero(module(torch.randn(2, 16, HIDDEN), make_visual(), maps)) == 0


def test_map_token_picks_the_tokens_with_the_highest_map_value():
    module, maps = MapTokenInterface(HIDDEN, topk=2), torch.zeros(1, 2, GRID * GRID)
    maps[0, 0, 10], maps[0, 0, 11], maps[0, 1, 63] = 0.9, 0.5, 0.7
    tokens, valid = module.condition_tokens(make_visual(1), maps)
    assert tokens.shape == (1, 4, 256) and valid.tolist() == [[True, True, True, False]]  # view 1 has one marked token


def test_map_token_without_a_map_is_well_defined_and_reads_only_the_null_token():
    module = MapTokenInterface(HIDDEN, topk=4)
    torch.nn.init.normal_(module.out.weight)
    out = module(torch.randn(2, 16, HIDDEN), make_visual(), torch.zeros(2, 2, GRID * GRID))
    assert torch.isfinite(out).all()
    other = module(torch.randn(2, 16, HIDDEN), make_visual(), torch.zeros(2, 2, GRID * GRID))
    assert torch.allclose(out[:, 0], other[:, 0], atol=1e-6)  # only the null token is read


def test_map_token_output_depends_on_the_map_once_trained():
    module = MapTokenInterface(HIDDEN, topk=2)
    torch.nn.init.normal_(module.out.weight)
    queries, visual = torch.randn(1, 16, HIDDEN), make_visual(1)
    a, b = torch.zeros(1, 2, GRID * GRID), torch.zeros(1, 2, GRID * GRID)
    a[0, 0, 3], b[0, 0, 40] = 1.0, 1.0
    assert not torch.allclose(module(queries, visual, a), module(queries, visual, b))


def test_image_tokens_takes_the_first_two_images_in_order_and_checks_the_count():
    ids = torch.full((1, 200), 1)
    ids[0, 5:5 + N_IMAGES * GRID * GRID] = IMAGE_TOKEN
    hidden = torch.arange(200.0)[None, :, None].expand(1, 200, 4)
    visual = image_tokens(hidden, ids, IMAGE_TOKEN)
    assert visual.shape == (1, 2, GRID * GRID, 4) and visual[0, 0, 0, 0] == 5 and visual[0, 1, 0, 0] == 5 + GRID * GRID
    with pytest.raises(RuntimeError):
        image_tokens(hidden, ids[:, :100], IMAGE_TOKEN)


class TinyOFT(torch.nn.Module):
    """The entry points of QwenOFT that the hook touches."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(HIDDEN, 3)
        config = SimpleNamespace(image_token_id=IMAGE_TOKEN)
        self.qwen_vl_interface = SimpleNamespace(model=SimpleNamespace(config=config))

    def _gather_action_token_embeddings(self, last_hidden, input_ids, action_token_id=None):
        return last_hidden[:, -16:]

    def forward(self, examples=None):
        n = len(examples)
        ids = torch.ones((n, 16 + N_IMAGES * GRID * GRID), dtype=torch.long)
        ids[:, : N_IMAGES * GRID * GRID] = IMAGE_TOKEN
        hidden = torch.arange(float(ids.shape[1]))[None, :, None].expand(n, -1, HIDDEN).clone() / 100
        return self.head(self._gather_action_token_embeddings(hidden, ids, action_token_id=1))

    def predict_action(self, examples=None):
        return self.forward(examples)


_PRISTINE = {name: TinyOFT.__dict__[name] for name in ("_gather_action_token_embeddings", "forward", "predict_action")}


def fresh_oft():
    """A new class with the original entry points: the hooks patch the class, so each case needs its own."""
    return type("FreshOFT", (TinyOFT,), {**_PRISTINE, "_injection_hooked": False, "_plan_hooked": False})


@pytest.mark.parametrize("mode,key,value", [("F", "plan", np.ones(PLAN_DIM, np.float32)),
                                            ("M", "plan_map", np.ones((2, GRID * GRID), np.float32))])
def test_attached_model_matches_the_base_until_the_interface_is_trained(mode, key, value):
    model, examples = TinyOFT(), [{key: value}] * 2
    before = model(examples).detach().clone()
    attach_injection(model, mode, HIDDEN, {"topk": 2})
    assert torch.equal(model(examples), before) and torch.equal(model.predict_action(examples), before)
    for p in model.plan_interface.parameters():
        torch.nn.init.normal_(p) if p.dim() > 1 else None
    assert not torch.equal(model(examples), before)
    assert torch.equal(model([{}] * 2), before)  # examples without the entry: the base output


def test_attach_rejects_other_modes():
    with pytest.raises(ValueError):
        attach_injection(TinyOFT(), "A", HIDDEN)


def test_plan_map_peaks_at_the_projected_contact_and_is_zero_without_a_plan():
    cameras = load_cameras()
    gripper = np.array([0.5, 0.0, 0.8])
    event = PlanEvent("grasp", gripper + np.array([0.05, 0.02, -0.10]), np.zeros(3), np.array([0.0, 1.0, 0.0]),
                      np.zeros(3), np.zeros(3))
    plan = plan_vector(event, gripper)
    maps = plan_map_grids(plan, gripper, cameras)
    assert maps.shape == (2, GRID * GRID) and maps.dtype == np.float32 and 0 < maps.max() <= 1
    for view, name in enumerate(DRAWN_CAMERAS):
        (u, v), = project(cameras[name], event.contact, 224)
        nearest = np.argmin(((cell_centres() - [u, v]) ** 2).sum(axis=1))
        assert np.argmax(maps[view]) == nearest
    assert not plan_map_grids(np.zeros(PLAN_DIM, np.float32), gripper, cameras).any()


def build_routed(cls, mode):
    torch.manual_seed(0)
    model = cls()
    if mode == "A":
        attach_interface(model, HIDDEN)
    else:
        attach_injection(model, mode, HIDDEN, {"topk": 2})
    torch.manual_seed(1)
    for parameter in model.plan_interface.parameters():
        parameter.data.normal_(0, 0.1)
    return model


@pytest.mark.parametrize("order", ["AFM", "MFA", "FAM"])
def test_routes_loaded_in_one_process_give_the_output_they_give_alone(order):
    examples = [{"plan": np.ones(PLAN_DIM, np.float32), "plan_map": np.ones((2, GRID * GRID), np.float32)}] * 2
    alone = {mode: build_routed(fresh_oft(), mode)(examples).detach() for mode in "AFM"}
    shared = fresh_oft()
    models = {mode: build_routed(shared, mode) for mode in order}  # every hook is on the class before the first call
    for mode in order:
        assert torch.allclose(models[mode](examples), alone[mode]), mode
        assert torch.allclose(models[mode].predict_action(examples), alone[mode]), mode
