"""Stage-5 mixtures with the S4-1 category-level counterfactual demonstrations (AFFO-63).

Same registration as `configs/rc365/data_registry_affo16/data_config.py` (copy it into the starVLA checkout's
`train_files/data_registry/`). The paths are relative to the data root `stage5_root_ab` that
`scripts/affordance/s4_1_gen_counterfactual.py --assemble` writes under `<run>/counterfactual/stage5_root_ab/`
(round 2: type (b) and type (a) samples together; round 1's `stage5_root/` holds (b) only). It holds symlinks to the
AFFO-16 pretrain tree and to the counterfactual bundles; nothing is copied or changed in the shared data folder.
Only pretrain data is listed: the counterfactual samples come from pretrain demonstrations, and
`tests/rc365/test_data_registry.py`-style checks must still find no `target` folder.

`CF_WEIGHT` is a placeholder for stage 5 to choose (sampling is proportional to the weights).
"""

_ROBOT_TAG = "panda_omron_robocasa365"
_DATE = "20250819"
HUMAN_WEIGHT = 0.4
CF_WEIGHT = 0.4

_MG_STAMP = {
    "CoffeeSetupMug": "2025-08-20-21-54-35",
    "OpenDrawer": "2025-08-20-21-55-00",
}


def _entries(tasks, cf_weight, base_weights=(1.0, HUMAN_WEIGHT)):
    entries = []
    for task in tasks:
        base = f"v1.0/pretrain/atomic/{task}/{_DATE}"
        if base_weights:
            entries.append((f"{base}/mg/demo/{_MG_STAMP[task]}/lerobot", base_weights[0], _ROBOT_TAG))
            entries.append((f"{base}/lerobot", base_weights[1], _ROBOT_TAG))
        entries.append((f"category_cf/{task}/lerobot", cf_weight, _ROBOT_TAG))
    return entries


DATASET_NAMED_MIXTURES = {
    # the counterfactual demonstrations alone (labels: <bundle>/category_labels/, plan-table layout of AFFO-20)
    **{f"s4_1_cf_{task}": _entries([task], 1.0, base_weights=None) for task in _MG_STAMP},
    # AFFO-16's mixture of the task plus the counterfactuals
    **{f"s4_1_rc365_pretrain_{task}_cf": _entries([task], CF_WEIGHT) for task in _MG_STAMP},
    "s4_1_rc365_pretrain_2tasks_cf": _entries(_MG_STAMP, CF_WEIGHT),
}
