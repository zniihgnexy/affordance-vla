"""Mixture of S7-2's format check (AFFO-90): the mug data of S5-1's K-GT mixture with the S7-2 bundle (same contact
points, other directions) in place of S4-1's counterfactual bundle. Not used for training; only
`scripts/rc365/s5_1_build_data.py check` reads it."""

_ROBOT_TAG = "panda_omron_robocasa365"
_BASE = "v1.0/pretrain/atomic/CoffeeSetupMug/20250819"

DATASET_NAMED_MIXTURES = {
    "s7_2_dir_check": [
        (f"{_BASE}/mg/demo/2025-08-20-21-54-35/lerobot", 1.0, _ROBOT_TAG),
        (f"{_BASE}/lerobot", 1.5, _ROBOT_TAG),
        ("category_cf/CoffeeSetupMug/lerobot", 1.5, _ROBOT_TAG),
    ],
}
