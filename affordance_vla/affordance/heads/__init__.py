"""Learned map heads of the affordance module (AFFO-54, S2-1): a regression head, a coarse grid head and a dense head.

They read cached patch features of a frozen vision encoder (any encoder: the features are plain arrays) and give the
module's layers back, so the module's deterministic decoder turns them into `interaction_record/v1`. Depends on torch
and
numpy only (torch is imported by `layers`, `losses`, `train`, `predict`; `targets` and `evaluate` are numpy only); it
knows no VLA and no simulator. `affordance_vla.affordance` does not import this sub-package.
"""
