"""Two more ways to give QwenOFT the plan (AFFO-55, S2-2), next to AFFO-20's route A (add) and D (draw).

QwenOFT reads the last-layer hidden states of its 16 action tokens, [B, 16, H], with an MLP head
(`_gather_action_token_embeddings`). Both interfaces below change exactly those states, right where the head reads them,
and start as the identity (the last layer is zero), so before any training step the model equals the base model.

* route F, `FiLMInterface`: the 21-number plan vector -> a per-channel scale (1 + gamma) and shift beta that are applied
  to every action token. With gamma = 0 it is route A; the scale is what is new.
* route M, `MapTokenInterface`: the plan enters only as a map. The Gaussian maps of `affordance_vla.plan.rc365_plan_map`
  (one per agent-view image, one value per visual token) pick the top-k visual tokens of each view out of the VLM's
  last-layer states; a small projection turns them into condition tokens (feature + where it is + how strongly the
  map marks it) and the action tokens read them through one cross-attention whose output layer starts at zero. No plan
  vector reaches the model in this route, so it measures the map path alone.

`attach_injection` adds the module as `model.plan_interface` (the name AFFO-20's learning-rate group and its checkpoints
use) and hooks the model class once; the examples' `plan` (F) or `plan_map` (M) entries are stashed by `forward` /
`predict_action` and read by the gather step. starVLA itself is not changed. Torch is needed.
"""
from __future__ import annotations

import functools

import numpy as np
import torch
from torch import nn

from affordance_vla.plan.rc365_plan import PLAN_DIM, keep_mask
from affordance_vla.plan.rc365_plan_map import GRID

INNER = 256
VIEWS = 2  # the agent-view images that carry a map (left, right); the wrist image is not mapped
N_IMAGES = 3  # images per sample, in the order of `CAMERA_KEYS`
MODES = ("F", "M")
MIN_MAP_VALUE = 1e-3  # a token whose map value is below this is no condition token


class FiLMInterface(nn.Module):
    """plan (B, PLAN_DIM) -> (scale, shift), each (B, 1, hidden); scale = 1 + gamma; the identity at initialisation.

    `keep` (AFFO-59, S3-1; default None = the whole plan): the names of the plan slices the module reads; the others are
    multiplied by zero before the first layer. This is the one place where fields are removed: training, open-loop and
    closed-loop evaluation all reach the plan through this module, moved plans included. The mask is not a parameter or
    a state-dict entry, so checkpoints of runs with and without it load the same way.
    """

    def __init__(self, hidden: int, plan_dim: int = PLAN_DIM, inner: int = INNER, keep: list[str] | None = None):
        super().__init__()
        self.hidden = hidden
        mask = keep_mask(keep)
        self.register_buffer("keep", None if mask is None else torch.from_numpy(mask), persistent=False)
        self.net = nn.Sequential(nn.Linear(plan_dim, inner), nn.SiLU(), nn.Linear(inner, 2 * hidden))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, plan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        plan = plan.to(self.net[0].weight.dtype)
        if self.keep is not None:
            plan = plan * self.keep.to(plan.dtype)
        gamma, beta = self.net(plan).unsqueeze(1).chunk(2, dim=-1)
        return 1.0 + gamma, beta


class MapTokenInterface(nn.Module):
    """Top-k visual tokens by map value -> condition tokens -> one cross-attention from the action tokens."""

    def __init__(self, hidden: int, topk: int = 4, grid: int = GRID, inner: int = INNER, heads: int = 4):
        super().__init__()
        self.topk, self.grid = topk, grid
        self.norm = nn.LayerNorm(hidden)
        self.feature = nn.Linear(hidden, inner)
        self.where = nn.Linear(3 + VIEWS, inner)  # (x, y, map value, view one-hot) of the token
        self.null = nn.Parameter(torch.zeros(inner))  # always attendable, so a sample without a map is well defined
        self.query = nn.Linear(hidden, inner)
        self.attention = nn.MultiheadAttention(inner, heads, batch_first=True)
        self.out = nn.Linear(inner, hidden)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def condition_tokens(self, visual: torch.Tensor, maps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """visual (B, V, N, H), maps (B, V, N) -> tokens (B, V * k, inner) and their validity (B, V * k)."""
        values, index = maps.topk(self.topk, dim=-1)  # (B, V, k)
        chosen = visual.gather(2, index.unsqueeze(-1).expand(-1, -1, -1, visual.shape[-1]))
        x, y = (index % self.grid + 0.5) / self.grid, (index // self.grid + 0.5) / self.grid
        view = torch.eye(VIEWS, device=maps.device, dtype=maps.dtype)[None, :, None, :].expand(*index.shape, VIEWS)
        where = torch.cat([x.unsqueeze(-1), y.unsqueeze(-1), values.unsqueeze(-1), view], dim=-1)
        tokens = self.feature(self.norm(chosen)) + self.where(where.to(self.where.weight.dtype))
        return tokens.flatten(1, 2), (values > MIN_MAP_VALUE).flatten(1)

    def forward(self, queries: torch.Tensor, visual: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
        """The residual (B, L, H) to add to the action tokens `queries` (B, L, H)."""
        dtype = self.query.weight.dtype
        tokens, valid = self.condition_tokens(visual.to(dtype), maps.to(dtype))
        keys = torch.cat([self.null.expand(len(tokens), 1, -1), tokens], dim=1)
        padding = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], dim=1)
        read, _ = self.attention(self.query(queries.to(dtype)), keys, keys, key_padding_mask=padding)
        return self.out(read)


def examples_entry(examples: list[dict], key: str, device: torch.device) -> torch.Tensor | None:
    """The examples' `key` entries stacked to a float tensor; None when the examples carry none."""
    if not examples or key not in examples[0]:
        return None
    return torch.as_tensor(np.stack([np.asarray(e[key], dtype=np.float32) for e in examples]), device=device)


def image_tokens(last_hidden: torch.Tensor, input_ids: torch.Tensor, image_token_id: int,
                 grid: int = GRID) -> torch.Tensor:
    """The states at the image-token positions, (B, V, grid * grid, H): the first VIEWS images, in picture order."""
    mask = input_ids == image_token_id
    expected = N_IMAGES * grid * grid
    if (mask.sum(dim=1) != expected).any():
        raise RuntimeError(f"expected {expected} image tokens per sample ({N_IMAGES} images of {grid}x{grid}), "
                           f"got {mask.sum(dim=1).tolist()}")
    visual = last_hidden[mask].reshape(len(last_hidden), N_IMAGES, grid * grid, last_hidden.shape[-1])
    return visual[:, :VIEWS]


def modulate(queries: torch.Tensor, interface: FiLMInterface | None, plan: torch.Tensor | None) -> torch.Tensor:
    """`queries` (B, L, H) scaled and shifted by the interface's output for `plan`; unchanged when either is missing."""
    if interface is None or plan is None:
        return queries
    scale, shift = interface(plan)
    return queries * scale.to(queries.dtype) + shift.to(queries.dtype)


def attach_injection(model: nn.Module, mode: str, hidden: int, settings: dict | None = None) -> nn.Module:
    """Add `model.plan_interface` (route `mode`, F or M); make the (QwenOFT) class read it; safe for several models."""
    if mode not in MODES:
        raise ValueError(f"injection mode must be one of {MODES}, got {mode!r}")
    settings = dict(settings or {})
    grid = int(settings.get("grid", GRID))
    topk = int(settings.get("topk", 4))
    keep = settings.get("keep")
    if keep is not None and mode != "F":
        raise ValueError("plan.keep is a setting of route F only")
    model.plan_interface = (FiLMInterface(hidden, keep=None if keep is None else list(keep)) if mode == "F"
                            else MapTokenInterface(hidden, topk, grid))
    model._injection_batch, model._injection_grid = {}, grid
    cls = type(model)
    if getattr(cls, "_injection_hooked", False):
        return model.plan_interface
    gather, forward, predict = cls._gather_action_token_embeddings, cls.forward, cls.predict_action

    def stash(method):
        @functools.wraps(method)
        def wrapped(self, examples=None, **kwargs):
            items = examples if isinstance(examples, list) else [examples]
            device = next(self.parameters()).device
            self._injection_batch = {key: examples_entry(items, key, device) for key in ("plan", "plan_map")}
            try:
                return method(self, examples, **kwargs)
            finally:
                self._injection_batch = {}
        return wrapped

    @functools.wraps(gather)
    def gather_with_injection(self, last_hidden, input_ids, *args, **kwargs):
        queries = gather(self, last_hidden, input_ids, *args, **kwargs)
        interface, batch = getattr(self, "plan_interface", None), getattr(self, "_injection_batch", {})
        if isinstance(interface, FiLMInterface):
            return modulate(queries, interface, batch.get("plan"))
        if isinstance(interface, MapTokenInterface) and batch.get("plan_map") is not None:
            token_id = self.qwen_vl_interface.model.config.image_token_id
            visual = image_tokens(last_hidden, input_ids, token_id, self._injection_grid)
            return queries + interface(queries, visual, batch["plan_map"]).to(queries.dtype)
        return queries

    cls._gather_action_token_embeddings = gather_with_injection
    cls.forward, cls.predict_action = stash(forward), stash(predict)
    cls._injection_hooked = True
    return model.plan_interface
