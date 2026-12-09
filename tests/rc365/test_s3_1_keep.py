"""S3-1 (AFFO-59): `plan.keep` zeroes plan slices inside the FiLM module and changes nothing when it is absent."""
import pytest
import torch

from affordance_vla.analysis.config_diff import differences, outside_sections
from affordance_vla.config import load_config
from affordance_vla.heads.rc365_injection import FiLMInterface, attach_injection
from affordance_vla.plan.rc365_plan import PLAN_DIM, SLICES, keep_mask

HIDDEN = 16
L1 = ["reach_far", "reach_near", "kind"]
L2 = ["reach_far", "reach_near", "approach", "closing", "kind"]


def trained_film(keep=None) -> FiLMInterface:
    torch.manual_seed(0)
    film = FiLMInterface(HIDDEN, keep=keep)
    for parameter in film.net.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    return film


def test_keep_mask_marks_the_named_slices_and_none_means_everything():
    assert keep_mask(None) is None
    mask = keep_mask(L1)
    assert mask.shape == (PLAN_DIM,) and mask.sum() == 9
    for name, part in SLICES.items():
        assert (mask[part] == (1.0 if name in L1 else 0.0)).all()
    assert keep_mask(list(SLICES)).tolist() == [1.0] * PLAN_DIM and keep_mask([]).sum() == 0


@pytest.mark.parametrize("bad", [["reach"], ["kind", "kind"]])
def test_keep_mask_rejects_unknown_and_repeated_names(bad):
    with pytest.raises(ValueError):
        keep_mask(bad)


def test_without_keep_the_module_is_the_module_of_s2_2():
    plain, torch_plan = trained_film(), torch.randn(5, PLAN_DIM)
    assert plain.keep is None and "keep" not in plain.state_dict()
    full = trained_film(list(SLICES))
    assert torch.equal(plain(torch_plan)[0], full(torch_plan)[0]) and torch.equal(plain(torch_plan)[1], full(torch_plan)[1])
    assert list(trained_film(L1).state_dict()) == list(plain.state_dict())  # checkpoints load either way


def test_a_zeroed_slice_does_not_reach_the_output_and_a_kept_one_does():
    film, plan = trained_film(L2), torch.randn(4, PLAN_DIM)
    for dropped in ("motion", "turn"):
        other = plan.clone()
        other[:, SLICES[dropped]] += 5.0
        assert torch.equal(film(plan)[0], film(other)[0])
    other = plan.clone()
    other[:, SLICES["approach"]] += 5.0
    assert not torch.equal(film(plan)[0], film(other)[0])


def test_keep_equals_zeroing_the_vector_before_a_module_without_keep():
    plan = torch.randn(3, PLAN_DIM)
    zeroed = plan * torch.from_numpy(keep_mask(L1))
    a, b = trained_film(L1)(plan), trained_film()(zeroed)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


class Tiny(torch.nn.Module):
    def _gather_action_token_embeddings(self, *a, **k):
        return None

    def forward(self, *a, **k):
        return None

    def predict_action(self, *a, **k):
        return None


def test_attach_injection_reads_keep_from_the_settings_and_refuses_it_for_other_routes():
    model = Tiny()
    attach_injection(model, "F", HIDDEN, {"mode": "F", "keep": L1})
    assert model.plan_interface.keep.sum() == 9
    other = Tiny.__new__(Tiny)
    torch.nn.Module.__init__(other)
    with pytest.raises(ValueError):
        attach_injection(other, "M", HIDDEN, {"mode": "M", "keep": L1})


def test_s3_1_configs_differ_from_s2_2_f_only_in_the_plan_and_the_run_id():
    base = load_config("configs/rc365/s2_2/F.yaml")
    for level, keep in (("L1", L1), ("L2", L2)):
        config = load_config(f"configs/rc365/s3_1/{level}.yaml")
        diff = differences(base, config)
        assert set(diff) == {"run_id", "framework.plan.keep"}, diff
        assert outside_sections(diff, ("run_id", "framework.plan")) == []
        assert config["framework"]["plan"]["keep"] == keep and config["trainer"] == base["trainer"]
    assert "keep" not in base["framework"]["plan"]
