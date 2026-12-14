"""Edit effect of a policy (AFFO-53): how much of an edit's intended change in the action chunk the policy realises.

Take one snapshot (the same images, state and instruction) and edit one thing in what the policy is given (a plan, a
record, a field of it). `pred_before` / `pred_after` are the policy's raw action chunks without and with the edit;
`label_change` is the change the edit *should* make to the chunk (the rewritten action label minus the demonstrated
one: for a plan moved to another contact, the actions that walk the new path). Writing dp = pred_after - pred_before
and dl = label_change, restricted to the entries the label defines (`mask`):

    signed   = <dp, dl> / |dl|          the change along the intended direction, in the chunk's own units
    gamma    = <dp, dl> / |dl|^2        the share of the intended change that the policy realises (1: all, 0: none,
                                        < 0: it moved the wrong way)
    cosine   = <dp, dl> / (|dp| |dl|)   whether the change points the right way, whatever its size

With no `label_change`, an edit *direction* (any vector of the chunk's shape) gives `signed` and `cosine` only; gamma
is undefined (nan). `dot`, `pred_sq` and `label_sq` are kept so that snapshots pool as ratios of sums
(`pooled`), which does not blow up on snapshots whose intended change is small. The control of an edit is the same edit
with a random direction and the same size (`paired_difference`: real minus control, snapshot by snapshot).

Only numpy is used; S1-2, S2-2 and S3-1 import this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class EditEffect:
    dot: float  # <dp, dl>
    pred_sq: float  # |dp|^2
    label_sq: float  # |dl|^2
    signed: float  # <dp, dl / |dl|>: the change along the intended direction (nan if the intended change is 0)
    sized: bool = True  # False for an edit given by a direction only: no size to compare with

    @property
    def gamma(self) -> float:
        return float(self.dot / self.label_sq) if self.sized and self.label_sq > EPS else float("nan")

    @property
    def cosine(self) -> float:
        denom = np.sqrt(self.pred_sq * self.label_sq)
        return float(self.dot / denom) if denom > EPS else float("nan")


def edit_effect(pred_before: np.ndarray, pred_after: np.ndarray, label_change: np.ndarray | None = None,
                direction: np.ndarray | None = None, mask: np.ndarray | None = None) -> EditEffect:
    """The effect of one edit on one snapshot. Give `label_change` (gamma, cosine, signed) or `direction` (signed,
    cosine); `mask` (same shape, bool) keeps the entries the label defines (default: all)."""
    if (label_change is None) == (direction is None):
        raise ValueError("give exactly one of label_change and direction")
    target = np.asarray(label_change if label_change is not None else direction, dtype=float)
    dp = np.asarray(pred_after, dtype=float) - np.asarray(pred_before, dtype=float)
    if dp.shape != target.shape:
        raise ValueError(f"shapes differ: output change {dp.shape}, label change or direction {target.shape}")
    keep = np.ones(dp.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if keep.shape != dp.shape:
        raise ValueError(f"mask shape {keep.shape} differs from {dp.shape}")
    dp, dl = dp[keep], target[keep]
    norm = float(np.linalg.norm(dl))
    dot = float(dp @ dl)
    return EditEffect(dot, float(dp @ dp), norm * norm, dot / norm if norm > EPS else float("nan"),
                      sized=label_change is not None)


def pooled(effects: Sequence[EditEffect]) -> dict[str, float]:
    """Snapshots pooled as ratios of sums: gamma = sum <dp,dl> / sum |dl|^2, cosine = sum <dp,dl> / sqrt(sum |dp|^2
    sum |dl|^2), signed = the mean of the per-snapshot signed changes."""
    if not effects:
        return {"gamma": float("nan"), "cosine": float("nan"), "signed": float("nan"), "n": 0}
    dot = sum(e.dot for e in effects)
    pred_sq, label_sq = sum(e.pred_sq for e in effects), sum(e.label_sq for e in effects)
    signed = [e.signed for e in effects if np.isfinite(e.signed)]
    sized = all(e.sized for e in effects)
    return {"gamma": float(dot / label_sq) if sized and label_sq > EPS else float("nan"),
            "cosine": float(dot / np.sqrt(pred_sq * label_sq)) if pred_sq * label_sq > EPS else float("nan"),
            "signed": float(np.mean(signed)) if signed else float("nan"), "n": len(effects)}


def _resample(groups: Sequence, rng: np.random.Generator) -> np.ndarray:
    """Indices of a cluster bootstrap sample: whole groups (all snapshots of one episode) drawn with replacement."""
    labels = np.asarray(groups)
    names = np.unique(labels)
    members = {name: np.flatnonzero(labels == name) for name in names}
    drawn = rng.choice(names, size=len(names), replace=True)
    return np.concatenate([members[name] for name in drawn])


def bootstrap(effects: Sequence[EditEffect], groups: Sequence, n_boot: int = 2000, seed: int = 0,
              level: float = 0.95, controls: Sequence[EditEffect] | None = None) -> dict[str, dict[str, float]]:
    """Pooled gamma, cosine and signed change with percentile intervals (clusters resampled whole). With `controls`
    (the same snapshots under the random-direction edit) also the difference real - control for gamma and cosine."""
    if controls is not None and len(controls) != len(effects):
        raise ValueError("controls must pair one-to-one with effects")
    rng = np.random.default_rng(seed)
    point = pooled(effects)
    draws: dict[str, list[float]] = {"gamma": [], "cosine": [], "signed": [], "gamma_minus_control": [],
                                     "cosine_minus_control": []}
    for _ in range(n_boot if len(effects) else 0):
        pick = _resample(groups, rng)
        sample = pooled([effects[i] for i in pick])
        for key in ("gamma", "cosine", "signed"):
            draws[key].append(sample[key])
        if controls is not None:
            other = pooled([controls[i] for i in pick])
            draws["gamma_minus_control"].append(sample["gamma"] - other["gamma"])
            draws["cosine_minus_control"].append(sample["cosine"] - other["cosine"])
    low, high = 100 * (1 - level) / 2, 100 * (1 + level) / 2

    def interval(value: float, values: list[float]) -> dict[str, float]:
        have = bool(values) and not np.all(np.isnan(values))
        return {"value": value, "low": float(np.nanpercentile(values, low)) if have else float("nan"),
                "high": float(np.nanpercentile(values, high)) if have else float("nan")}

    out = {key: interval(point[key], draws[key]) for key in ("gamma", "cosine", "signed")}
    if controls is not None:
        control = pooled(controls)
        out["gamma_minus_control"] = interval(point["gamma"] - control["gamma"], draws["gamma_minus_control"])
        out["cosine_minus_control"] = interval(point["cosine"] - control["cosine"], draws["cosine_minus_control"])
        out["control_gamma"] = {"value": control["gamma"], "low": float("nan"), "high": float("nan")}
    out["n"] = {"value": float(len(effects)), "low": float("nan"), "high": float("nan")}
    return out
