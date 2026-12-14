"""Q7 gain from predictions (AFFO-53): a fake policy with a known gain."""
import numpy as np
import pytest

from affordance_vla.analysis.q7_gain import branch, by_task, fit_and_shift, gain_summary

N, H, D = 24, 16, 12


def fake(gain_real: float, gain_ctrl: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    label = rng.normal(size=(N, 3, H, D)).astype(np.float32)
    mask = np.zeros((N, 3, H, D), dtype=bool)
    mask[..., :7] = True
    base = rng.normal(size=(N, H, D)).astype(np.float32)
    pred = np.zeros((N, 8, H, D), dtype=np.float32)
    pred[:, :] = base[:, None]
    pred[:, 1] += gain_real * label[:, 0] * mask[:, 0]
    pred[:, 2] += gain_ctrl * label[:, 1] * mask[:, 1]
    pred[:, 3] += gain_ctrl * label[:, 2] * mask[:, 2]
    pred[:, 6] += 0.0   # blind to the plan when the images are grey
    return pred, label, mask


def test_a_policy_that_realises_80_percent_has_gamma_0_8_and_the_control_is_zero():
    pred, label, mask = fake(0.8, 0.0)
    out = gain_summary(pred, label, mask, [i // 2 for i in range(N)], n_boot=100, seed=0)
    assert out["real"]["gamma"]["value"] == pytest.approx(0.8)
    assert out["real"]["cosine"]["value"] == pytest.approx(1.0)
    assert out["control"]["gamma"]["value"] == pytest.approx(0.0, abs=1e-6)
    assert out["real_vs_control"]["gamma_minus_control"]["value"] == pytest.approx(0.8)
    assert out["blank_real"]["gamma"]["value"] == pytest.approx(0.0, abs=1e-6)
    assert out["real"]["gamma"]["low"] - 1e-6 <= 0.8 <= out["real"]["gamma"]["high"] + 1e-6


def test_a_policy_that_follows_any_move_equally_has_no_difference_to_the_control():
    pred, label, mask = fake(0.5, 0.5)
    out = gain_summary(pred, label, mask, list(range(N)), n_boot=100, seed=0)
    assert out["real_vs_control"]["gamma_minus_control"]["value"] == pytest.approx(0.0, abs=1e-6)


def test_fit_and_shift_and_task_split():
    pred, label, mask = fake(1.0, 0.0)
    chunk = pred[:, 0].copy()
    stats = fit_and_shift(pred, chunk, mask)
    assert stats["demo_mae"] == 0.0 and stats["move_real"] > 0 and stats["move_control"] == 0.0
    tasks = ["a"] * 12 + ["b"] * 12
    split = by_task(pred, label, mask, tasks)
    assert split["a"]["real"]["gamma"] == pytest.approx(1.0) and split["b"]["control"]["gamma"] == pytest.approx(0.0)


def test_branch_follows_the_fixed_thresholds():
    assert branch(0.75, 0.2, 0.7, 0.3, 0.1) == "high"
    assert branch(0.20, 0.15, 0.7, 0.3, 0.1) == "low and flat"
    assert branch(0.25, 0.05, 0.7, 0.3, 0.1) == "low but rising"
    assert branch(0.50, 0.1, 0.7, 0.3, 0.1) == "in between"
    assert branch(0.2, None, 0.7, 0.3, 0.1).startswith("low")
    assert branch(float("nan"), 0.1, 0.7, 0.3, 0.1) == "undefined"
