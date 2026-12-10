"""Edit effect (AFFO-53): synthetic edits with known answers."""
import numpy as np
import pytest

from affordance_vla.analysis.edit_effect import bootstrap, edit_effect, pooled

H, D = 16, 12


def chunk(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(H, D))


def test_half_of_the_label_change_gives_gamma_half_and_cosine_one():
    before, change = chunk(0), chunk(1)
    effect = edit_effect(before, before + 0.5 * change, label_change=change)
    assert effect.gamma == pytest.approx(0.5)
    assert effect.cosine == pytest.approx(1.0)
    assert effect.signed == pytest.approx(0.5 * np.linalg.norm(change))


def test_no_change_gives_gamma_zero():
    before, change = chunk(0), chunk(1)
    effect = edit_effect(before, before, label_change=change)
    assert effect.gamma == 0.0 and np.isnan(effect.cosine)  # no change: no direction either


def test_the_wrong_way_is_negative_and_an_orthogonal_change_is_zero():
    change = np.zeros((H, D))
    change[:, 0] = 1.0
    wrong = edit_effect(np.zeros((H, D)), -2.0 * change, label_change=change)
    assert wrong.gamma == pytest.approx(-2.0) and wrong.cosine == pytest.approx(-1.0)
    side = np.zeros((H, D))
    side[:, 1] = 3.0
    assert edit_effect(np.zeros((H, D)), side, label_change=change).gamma == pytest.approx(0.0)


def test_only_masked_entries_count():
    before, change = np.zeros((H, D)), np.zeros((H, D))
    change[:, 0] = 1.0
    after = np.zeros((H, D))
    after[:, 0] = 0.25
    after[:, 5] = 100.0  # a change in an entry the label does not define
    mask = np.zeros((H, D), dtype=bool)
    mask[:, 0] = True
    effect = edit_effect(before, after, label_change=change, mask=mask)
    assert effect.gamma == pytest.approx(0.25) and effect.cosine == pytest.approx(1.0)


def test_direction_only_has_signed_change_and_cosine_but_no_gamma():
    direction = np.zeros((H, D))
    direction[:, 2] = 4.0
    after = np.zeros((H, D))
    after[:, 2] = 0.1
    effect = edit_effect(np.zeros((H, D)), after, direction=direction)
    assert np.isnan(effect.gamma)
    assert effect.cosine == pytest.approx(1.0)
    assert effect.signed == pytest.approx(0.1 * np.sqrt(H))


def test_arguments_are_checked():
    a = chunk(0)
    with pytest.raises(ValueError):
        edit_effect(a, a)
    with pytest.raises(ValueError):
        edit_effect(a, a, label_change=a, direction=a)
    with pytest.raises(ValueError):
        edit_effect(a, a, label_change=a[:5])


def test_zero_label_change_gives_nan():
    effect = edit_effect(chunk(0), chunk(1), label_change=np.zeros((H, D)))
    assert np.isnan(effect.gamma) and np.isnan(effect.cosine) and np.isnan(effect.signed)


def test_pooling_is_a_ratio_of_sums():
    big, small = chunk(1), 0.01 * chunk(2)
    effects = [edit_effect(np.zeros((H, D)), 1.0 * big, label_change=big),
               edit_effect(np.zeros((H, D)), -50.0 * small, label_change=small)]
    # the second snapshot has gamma -50 alone, but a tiny label change: pooled gamma stays near 1
    assert effects[1].gamma == pytest.approx(-50.0)
    assert pooled(effects)["gamma"] == pytest.approx(1.0, abs=0.01)


def test_bootstrap_interval_covers_the_true_gamma_and_the_control_difference():
    rng = np.random.default_rng(0)
    real, control, groups = [], [], []
    for k in range(60):
        change = rng.normal(size=(H, D))
        noise = 0.3 * rng.normal(size=(H, D))
        real.append(edit_effect(np.zeros((H, D)), 0.8 * change + noise, label_change=change))
        other = rng.normal(size=(H, D))  # the same edit with a random direction of the same size
        control.append(edit_effect(np.zeros((H, D)), 0.1 * other + noise, label_change=other))
        groups.append(k // 2)  # two snapshots per episode
    out = bootstrap(real, groups, n_boot=300, seed=1, controls=control)
    assert out["gamma"]["low"] < 0.8 < out["gamma"]["high"]
    assert 0.55 < out["gamma_minus_control"]["value"] < 0.85
    assert out["gamma_minus_control"]["low"] > 0.0
    assert out["n"]["value"] == 60


def test_bootstrap_of_nothing_is_nan_not_a_crash():
    out = bootstrap([], [], n_boot=10)
    assert np.isnan(out["gamma"]["value"])
