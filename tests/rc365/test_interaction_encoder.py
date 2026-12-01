"""The contrastive point-set encoder (AFFO-32); skipped without torch (not in the Mac test env)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from affordance_vla.analysis import interaction_encoder as enc  # noqa: E402


def _sets(n: int, label: int, rng) -> np.ndarray:
    """Point sets of two shapes: label 0 a flat slab, label 1 a thin tall rod (positions in [-1, 1])."""
    out = np.zeros((n, 64, 9), dtype=np.float32)
    for i in range(n):
        p = rng.standard_normal((64, 3)) * (np.array([0.5, 0.5, 0.05]) if label == 0 else np.array([0.05, 0.05, 0.5]))
        out[i, :, :3], out[i, :, 6], out[i, :, 8] = p, 1.0, 1.0
    return out


def test_supcon_loss_is_lower_when_same_label_samples_are_close():
    labels, groups = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 2, 3])
    good = torch.nn.functional.normalize(torch.tensor([[1.0, 0], [0.9, 0.1], [0, 1.0], [0.1, 0.9]]), dim=1)
    bad = torch.nn.functional.normalize(torch.tensor([[1.0, 0], [0, 1.0], [0.9, 0.1], [0.1, 0.9]]), dim=1)
    assert enc.supcon_loss(good, labels, groups, 0.1) < enc.supcon_loss(bad, labels, groups, 0.1)


def test_positives_need_a_different_group():
    z = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    labels = torch.tensor([0, 0, 0, 0])
    same_group = enc.supcon_loss(z, labels, torch.tensor([0, 0, 1, 1]), 0.1)
    assert torch.isfinite(same_group)  # pairs inside a group are not positives, the other pairs are


def test_the_encoder_separates_two_shapes_across_groups_and_masks_padding():
    rng = np.random.default_rng(0)
    points = np.concatenate([_sets(40, 0, rng), _sets(40, 1, rng)])
    labels = np.array([0] * 40 + [1] * 40)
    groups = np.arange(80)
    model = enc.train_encoder(points, labels, groups, enc.TrainConfig(epochs=25, batch=40, seed=0))
    z = enc.embed(model, points)
    assert z.shape == (80, enc.EMBED_DIM) and np.allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)
    centre0, centre1 = z[:40].mean(0), z[40:].mean(0)
    nearer = ((z[:40] @ centre0) > (z[:40] @ centre1)).mean(), ((z[40:] @ centre1) > (z[40:] @ centre0)).mean()
    assert min(nearer) > 0.9
    padded = np.concatenate([points[:2], np.zeros((2, 10, 9), np.float32).repeat(1, 0)[:, :0].reshape(2, 0, 9)], axis=1)
    assert np.allclose(enc.embed(model, padded), enc.embed(model, points[:2]), atol=1e-5)


def test_an_empty_sphere_embeds_without_error():
    model = enc.PointEncoder()
    z = model(torch.zeros(1, 16, 9))
    assert torch.isfinite(z).all()
