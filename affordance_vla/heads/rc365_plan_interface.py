"""Route A (AFFO-20): the plan as an embedding added to what the action head reads.

QwenOFT reads the hidden states of its 16 action tokens (`_gather_action_token_embeddings`, [B, 16, H]) with an MLP
head. `PlanInterface` maps the 21-number plan through a small MLP to one H-vector per sample and adds it to all 16
queries, right where the head reads them: the plan reaches the head directly and, through the language model, only as
far as the adapters learn to use it. The last layer starts at zero, so before any training step the model's output is
exactly the base model's (`tests/rc365/test_plan_interface.py`, and `scripts/rc365/check_plan_interface.py` on the real
checkpoint). Samples without a plan give the all-zero vector, which the MLP maps to a learned constant.

`attach_interface` adds the module as `model.plan_interface` and hooks the class once (starVLA itself is not changed):
the examples' `plan` entries are stashed by `forward` / `predict_action` and read by the gather step. Torch is needed.
"""
from __future__ import annotations

import functools

import numpy as np
import torch
from torch import nn

from affordance_vla.plan.rc365_plan import PLAN_DIM

INNER = 256


class PlanInterface(nn.Module):
    """plan (B, PLAN_DIM) -> (B, 1, hidden); exactly zero at initialisation."""

    def __init__(self, hidden: int, plan_dim: int = PLAN_DIM, inner: int = INNER):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(plan_dim, inner), nn.SiLU(), nn.Linear(inner, hidden))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, plan: torch.Tensor) -> torch.Tensor:
        return self.net(plan.to(self.net[0].weight.dtype)).unsqueeze(1)


def examples_plan(examples: list[dict], device: torch.device) -> torch.Tensor | None:
    """(B, PLAN_DIM) float tensor of the examples' `plan` entries; None when the examples carry none."""
    if not examples or "plan" not in examples[0]:
        return None
    return torch.as_tensor(np.stack([np.asarray(e["plan"], dtype=np.float32) for e in examples]), device=device)


def add_plan(queries: torch.Tensor, interface: nn.Module | None, plan: torch.Tensor | None) -> torch.Tensor:
    """`queries` (B, L, H) plus the interface's embedding of `plan`; unchanged when either is missing.

    AFFO-55: only route A's own `PlanInterface` is applied here; the FiLM and map-token interfaces of S2-2 have their
    own hook (rc365_injection.py), and several routes can be loaded in one process (the open-loop job).
    """
    if not isinstance(interface, PlanInterface) or plan is None:
        return queries
    return queries + interface(plan).to(queries.dtype)


def attach_interface(model: nn.Module, hidden: int) -> PlanInterface:
    """Add `model.plan_interface` and make the (QwenOFT) class read it; safe to call for several models."""
    model.plan_interface = PlanInterface(hidden)
    model._plan_batch = None
    cls = type(model)
    if getattr(cls, "_plan_hooked", False):
        return model.plan_interface
    gather, forward, predict = cls._gather_action_token_embeddings, cls.forward, cls.predict_action

    def stash(method):
        @functools.wraps(method)
        def wrapped(self, examples=None, **kwargs):
            plan = examples_plan(examples if isinstance(examples, list) else [examples], next(self.parameters()).device)
            self._plan_batch = plan
            try:
                return method(self, examples, **kwargs)
            finally:
                self._plan_batch = None
        return wrapped

    @functools.wraps(gather)
    def gather_with_plan(self, *args, **kwargs):
        return add_plan(gather(self, *args, **kwargs), getattr(self, "plan_interface", None),
                        getattr(self, "_plan_batch", None))

    cls._gather_action_token_embeddings = gather_with_plan
    cls.forward, cls.predict_action = stash(forward), stash(predict)
    cls._plan_hooked = True
    return model.plan_interface
