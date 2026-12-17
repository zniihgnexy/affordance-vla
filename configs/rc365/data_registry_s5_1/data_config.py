"""Mixture of S5-1's K-GT run (AFFO-66): AFFO-20's eight-task mixture (`affo20_rc365_plan_8tasks`: MimicGen weight 1.0, human
demonstrations 1.5, sampled per dataset, not per frame) plus the S4-1 category-level counterfactual bundles of CoffeeSetupMug (M)
and OpenDrawer (D), each with the weight of a human demonstration folder (the only plan-carrying source of the base mixture).

Copied by scripts/rc365/run_s5_1_train_gpu.sh into the starVLA checkout as
examples/simBenchmarks/AFFO66_rc365/train_files/data_registry/data_config.py (standalone: no repository imports). The data
root is `<run>/data_root` of scripts/rc365/s5_1_build_data.py: `v1.0` links to the shared data, `category_cf/<task>/lerobot`
to S4-1's bundles with the excluded sample removed. Only `pretrain` folders and the counterfactuals of pretrain demonstrations.
"""

_ROBOT_TAG = "panda_omron_robocasa365"
_DATE = "20250819"
HUMAN_WEIGHT = 1.5
CF_WEIGHT = 1.5

_MG_STAMP = {
    "CoffeeSetupMug": "2025-08-20-21-54-35",
    "PickPlaceCounterToCabinet": "2025-08-20-21-56-25",
    "PickPlaceCounterToStove": "2025-08-20-22-33-04",
    "PickPlaceSinkToCounter": "2025-08-20-22-34-07",
    "OpenDrawer": "2025-08-20-21-55-00",
    "OpenCabinet": "2025-08-20-21-54-43",
    "TurnOffStove": "2025-08-21-10-12-48",
    "TurnOnSinkFaucet": "2025-08-21-12-24-03",
}
_CF_TASKS = ("CoffeeSetupMug", "OpenDrawer")


def _entries(tasks, human_weight, cf_weight):
    entries = []
    for task in tasks:
        base = f"v1.0/pretrain/atomic/{task}/{_DATE}"
        entries.append((f"{base}/mg/demo/{_MG_STAMP[task]}/lerobot", 1.0, _ROBOT_TAG))
        entries.append((f"{base}/lerobot", human_weight, _ROBOT_TAG))
        if task in _CF_TASKS:
            entries.append((f"category_cf/{task}/lerobot", cf_weight, _ROBOT_TAG))
    return entries


DATASET_NAMED_MIXTURES = {
    "s5_1_kgt_8tasks": _entries(_MG_STAMP, HUMAN_WEIGHT, CF_WEIGHT),
}
