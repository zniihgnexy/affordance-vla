"""Mixture of AFFO-20 (plan obedience): the eight pretrain tasks as in AFFO-16, with the human demonstrations weighted up.

Copied by scripts/rc365/run_train_plan_gpu.sh into the starVLA checkout as
examples/simBenchmarks/AFFO20_rc365/train_files/data_registry/data_config.py. Only the human demonstrations carry a
plan (the MimicGen ones cannot be replayed), so they get weight 1.5 instead of AFFO-16's 0.4: about 60 % of the samples
instead of 29 %. All four AFFO-20 trainings (R0-R3) use this mixture. Only `pretrain` folders are listed
(tests/rc365/test_data_registry.py fails if a `target` folder ever appears).
"""

_ROBOT_TAG = "panda_omron_robocasa365"
_DATE = "20250819"
HUMAN_WEIGHT = 1.5

# task -> time stamp of its MimicGen folder (same as data_registry_affo16)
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


def _entries(tasks, human_weight):
    entries = []
    for task in tasks:
        base = f"v1.0/pretrain/atomic/{task}/{_DATE}"
        entries.append((f"{base}/mg/demo/{_MG_STAMP[task]}/lerobot", 1.0, _ROBOT_TAG))
        entries.append((f"{base}/lerobot", human_weight, _ROBOT_TAG))
    return entries


DATASET_NAMED_MIXTURES = {
    "affo20_rc365_plan_8tasks": _entries(_MG_STAMP, HUMAN_WEIGHT),
}
