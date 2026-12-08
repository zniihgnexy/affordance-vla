"""Frozen Qwen3-VL features for the map heads (AFFO-54, S2-1). An adapter: it needs transformers and the model
weights, the
affordance module does not.

Images go through the model's own image processor exactly as the QwenOFT policy feeds them (a 224 px frame is resized to
256 px by the processor's minimum size, so the vision encoder sees a 16 x 16 grid of 16 px patches). Two feature sets
per
image, from one forward pass of the vision tower:

- `patch` (256, 1024): the output of the last vision block, before the 2 x 2 merge, raster order (the encoder's token
order
  is by 2 x 2 groups; it is put back);
- `merged` (64, 2560): the merger's output, the 8 x 8 tokens the language model gets (the encoder's order is raster).

The instruction embedding: the frozen language model run on the instruction text alone (no image, no chat template),
mean of
its last hidden states over the instruction's tokens (2560).
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

GRID = 16  # patches per side after the processor's resize of a 224 px frame


def ungroup(tokens: torch.Tensor, grid: int = GRID, merge: int = 2) -> torch.Tensor:
    """(grid*grid, C) tokens ordered by merge x merge groups -> raster order."""
    c = tokens.shape[-1]
    t = tokens.reshape(grid // merge, grid // merge, merge, merge, c).permute(0, 2, 1, 3, 4)
    return t.reshape(grid * grid, c)


class QwenFeatures:
    def __init__(self, model_dir: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = device
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, dtype=dtype).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self._pre_merge: list[torch.Tensor] = []
        self.model.model.visual.merger.register_forward_pre_hook(lambda _m, args: self._pre_merge.append(args[0]))

    @torch.no_grad()
    def images(self, images: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """`images`: uint8 (H, W, 3). Returns patch (n, 256, 1024) and merged (n, 64, 2560), float16 on the CPU."""
        proc = self.processor.image_processor([Image.fromarray(i) for i in images], return_tensors="pt")
        grid = proc["image_grid_thw"]
        if not (grid[:, 1:] == GRID).all():
            raise ValueError(f"expected {GRID} x {GRID} patches per image, the processor gave {grid.tolist()[:2]}")
        self._pre_merge.clear()
        merged, _deepstack = self.model.model.visual(
            proc["pixel_values"].to(self.device, self.model.dtype), grid_thw=grid.to(self.device)
        )
        n = len(images)
        pre = self._pre_merge[-1].reshape(n, GRID * GRID, -1)
        merged = merged.reshape(n, (GRID // 2) ** 2, -1)
        patch = torch.stack([ungroup(p) for p in pre])
        return patch.half().cpu(), merged.half().cpu()

    @torch.no_grad()
    def instructions(self, texts: list[str]) -> np.ndarray:
        tok = self.processor.tokenizer
        out = []
        for t in texts:
            ids = tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
            h = self.model.model.language_model(input_ids=ids).last_hidden_state[0]
            out.append(h.float().mean(0).cpu().numpy())
        return np.stack(out)
