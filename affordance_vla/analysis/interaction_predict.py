"""Predicting the contact from an approach moment (AFFO-32, check 3): kNN, ridge regression and a small MLP, all on
CPU. Inputs are the standardised feature matrices of `interaction_checks.assemble`; outputs are unit direction vectors
(closing line at t0, motion after t0, both in the gripper frame of the input moment) or an action type.

Every model is fitted on the training events only; the ridge penalty is chosen by grouped cross-validation inside
the training events. Rows whose label is unset (NaN) are left out of the fit and of the score.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.analysis.interaction_checks import line_angle_deg, pairwise, vector_angle_deg

RIDGE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
KNN_K = 5
MLP_HIDDEN, MLP_EPOCHS, MLP_LR, MLP_DECAY = 64, 400, 3e-3, 1e-3
MLP_THREADS = 2


def _unit_rows(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n < 1e-9, 1.0, n)


def knn_vectors(gx: np.ndarray, gy: np.ndarray, qx: np.ndarray, k: int = KNN_K) -> np.ndarray:
    """Mean of the labels of the k nearest training events, normalised."""
    order = np.argsort(pairwise(qx, gx), axis=1)[:, :k]
    return _unit_rows(gy[order].mean(axis=1))


def ridge_fit(x: np.ndarray, y: np.ndarray, penalty: float) -> tuple[np.ndarray, np.ndarray]:
    """Ridge regression with an unpenalised bias: (weights (d, out), bias (out,)). The system is solved in the smaller
    of the feature space and the sample space."""
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mean_x, y - mean_y
    if xc.shape[1] <= xc.shape[0]:
        w = np.linalg.solve(xc.T @ xc + penalty * np.eye(xc.shape[1]), xc.T @ yc)
    else:
        w = xc.T @ np.linalg.solve(xc @ xc.T + penalty * np.eye(xc.shape[0]), yc)
    return w, mean_y - mean_x @ w


def ridge_predict(model: tuple[np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    return x @ model[0] + model[1]


def choose_penalty(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5) -> float:
    """The ridge penalty with the smallest mean squared error under grouped cross-validation (by kitchen)."""
    labels = sorted(set(groups))
    fold_of = {g: i % folds for i, g in enumerate(np.random.default_rng(0).permutation(labels))}
    fold = np.array([fold_of[g] for g in groups])
    scores = []
    for penalty in RIDGE_GRID:
        err = 0.0
        for f in range(folds):
            test = fold == f
            if test.all() or not test.any():
                continue
            err += ((ridge_predict(ridge_fit(x[~test], y[~test], penalty), x[test]) - y[test]) ** 2).sum()
        scores.append(err)
    return RIDGE_GRID[int(np.argmin(scores))]


def mlp_fit_predict(x: np.ndarray, y: np.ndarray, qx: np.ndarray, classes: int | None, seed: int = 0) -> np.ndarray:
    """A one-hidden-layer MLP (cosine loss for directions, cross-entropy for `classes`); returns the query outputs
    (unit vectors, or class probabilities)."""
    import torch

    torch.set_num_threads(MLP_THREADS)  # the server is shared: never take all its cores
    torch.manual_seed(seed)
    out_dim = classes or y.shape[1]
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], MLP_HIDDEN), torch.nn.ReLU(), torch.nn.Linear(MLP_HIDDEN, out_dim)
    )
    opt = torch.optim.Adam(net.parameters(), lr=MLP_LR, weight_decay=MLP_DECAY)
    tx, ty, tq = (torch.as_tensor(a, dtype=torch.float32) for a in (x, y, qx))
    for _ in range(MLP_EPOCHS):
        opt.zero_grad()
        out = net(tx)
        if classes:
            loss = torch.nn.functional.cross_entropy(out, ty.long())
        else:
            loss = (1 - torch.nn.functional.cosine_similarity(out, ty, dim=1)).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = net(tq)
        return torch.softmax(out, 1).numpy() if classes else torch.nn.functional.normalize(out, dim=1).numpy()


def predict_directions(
    method: str, gx: np.ndarray, gy: np.ndarray, groups: np.ndarray, qx: np.ndarray, seed: int = 0
) -> np.ndarray:
    """Unit vectors for the query rows from training rows (`gx`, `gy`; every row of `gy` must be finite)."""
    if method == "knn":
        return knn_vectors(gx, gy, qx)
    if method == "ridge":
        return _unit_rows(ridge_predict(ridge_fit(gx, gy, choose_penalty(gx, gy, groups)), qx))
    if method == "mlp":
        return mlp_fit_predict(gx, gy, qx, None, seed)
    raise ValueError(method)


def predict_classes(
    method: str, gx: np.ndarray, gy: np.ndarray, groups: np.ndarray, qx: np.ndarray, seed: int = 0
) -> np.ndarray:
    """Class indices (gy holds indices 0..C-1) for the query rows."""
    classes = int(gy.max()) + 1
    if method == "knn":
        order = np.argsort(pairwise(qx, gx), axis=1)[:, :KNN_K]
        votes = np.stack([np.bincount(gy[o], minlength=classes) for o in order])
        return votes.argmax(axis=1)
    onehot = np.eye(classes)[gy]
    if method == "ridge":
        return ridge_predict(ridge_fit(gx, onehot, choose_penalty(gx, onehot, groups)), qx).argmax(axis=1)
    if method == "mlp":
        return mlp_fit_predict(gx, gy, qx, classes, seed).argmax(axis=1)
    raise ValueError(method)


def angle_summary(true: np.ndarray, pred: np.ndarray, line: bool) -> dict:
    """Median / mean angle and the share within 15 and 30 degrees, over the rows where both are finite."""
    ok = np.isfinite(true).all(axis=1) & np.isfinite(pred).all(axis=1)
    if not ok.any():
        return {"n": 0, "median_deg": None, "mean_deg": None, "within_15": None, "within_30": None}
    err = (line_angle_deg if line else vector_angle_deg)(true[ok], pred[ok])
    return {
        "n": int(ok.sum()),
        "median_deg": float(np.median(err)),
        "mean_deg": float(err.mean()),
        "within_15": float((err <= 15).mean()),
        "within_30": float((err <= 30).mean()),
    }
