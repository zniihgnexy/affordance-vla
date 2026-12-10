"""What the plan changes in a starVLA training sample (AFFO-20), and the hook that applies it to the stock loader.

`apply_plan(sample, task, episode, step, ...)` takes the loader's sample (`action` (16, 12), `image` (list of PIL
images in the order of the dataset's camera keys, `lang`) and returns it with the plan:

- mode `A`: `sample['plan']` is the plan vector; the images are untouched;
- mode `D`: no vector; the plan is drawn on the two agent-view images (`rc365_plan_draw.py`);
- mode `M` (AFFO-55): `sample['plan_map']`, the Gaussian maps of `rc365_plan_map.py`; no vector, images untouched;
- all: with probability `p_moved` the plan is moved and the actions rewritten (counterfactual), and `action_mask` marks
  the entries the loss may use (all True for demonstrated samples; the loss of the loader is the same mean then).

Samples of episodes without a label (MimicGen, unlabelled humans) get no plan, no drawing and an all-True mask.
`install_loader_hook()` wraps `LeRobotSingleDataset.get_step_data` (to learn which (episode, step) a sample is) and
`_pack_sample` (to apply the plan); the settings come from `datasets.vla_data.plan` of the training config.
"""
from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np

from affordance_vla.plan.rc365_plan_map import plan_map_grids
from affordance_vla.sim.rc365_plan_draw import draw_plan_on_views, load_cameras
from affordance_vla.training.rc365_plan_data import PlanTable

CAMERA_KEYS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")  # the loader's video_keys order
TASK_IN_PATH = re.compile(r"/atomic/([A-Za-z]+)/")
# AFFO-66: S4-1 counterfactual bundles of a stage-5 data root
CF_TASK_IN_PATH = re.compile(r"/category_cf/([A-Za-z]+)/")
MODES = ("A", "D", "M")


def apply_plan(sample: dict, table: PlanTable, mode: str, task: str, episode: int, step: int,
               rng: np.random.Generator, p_moved: float, p_other: float, cameras: dict,
               map_settings: dict | None = None) -> dict:
    """The sample with the plan applied (a new dict; the input is not changed)."""
    if mode not in MODES:
        raise ValueError(f"plan mode must be one of {MODES}, got {mode!r}")
    chunk = np.asarray(sample["action"], dtype=np.float32)
    choice = table.choose(task, episode, step, chunk, rng, p_moved, p_other)
    out = {**sample, "action": choice.chunk.astype(sample["action"].dtype), "action_mask": choice.valid,
           "plan_kind": choice.kind}
    if mode == "A":
        out["plan"] = choice.plan
    elif mode == "M":  # AFFO-55 route M: the plan as Gaussian maps on the visual-token grid, no vector
        rel = table.episodes[(task, episode)].rel if table.has(task, episode) else None
        gripper = np.zeros(3) if rel is None else rel[min(step, len(rel) - 1)]
        out["plan_map"] = plan_map_grids(choice.plan, gripper, cameras, **(map_settings or {}))
    elif choice.kind != "none":
        gripper = table.episodes[(task, episode)].rel[min(step, len(table.episodes[(task, episode)].rel) - 1)]
        out["image"] = draw_plan_on_views(list(sample["image"]), CAMERA_KEYS, choice.plan, gripper, cameras)
    return out


def install_loader_hook() -> None:
    """Wrap the stock loader once; a no-op for configs without `datasets.vla_data.plan`."""
    from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset

    if getattr(LeRobotSingleDataset, "_plan_hooked", False):
        return
    get_step_data, pack = LeRobotSingleDataset.get_step_data, LeRobotSingleDataset._pack_sample

    def get_step_data_with_key(self, trajectory_id, base_index):
        self._plan_key = (int(trajectory_id), int(base_index))
        return get_step_data(self, trajectory_id, base_index)

    def pack_with_plan(self, data):
        sample = pack(self, data)
        settings = None if self.data_cfg is None else self.data_cfg.get("plan")
        if not settings or settings.get("mode") in (None, "none"):
            return sample
        state = getattr(self, "_plan_state", None)
        if state is None:
            state = self._plan_state = _load_state(self, settings)
        episode, step = self._plan_key
        calls = state["calls"] = state["calls"] + 1
        seed = [int(settings.get("seed", 0)), zlib.crc32(f"{state['task']}/{episode}/{step}".encode()), calls]
        return apply_plan(sample, state["table"], settings["mode"], state["task"], episode, step,
                          np.random.default_rng(seed), float(settings.get("p_moved", 0.0)),
                          float(settings.get("p_other", 0.0)), state["cameras"],
                          {k: settings[k] for k in ("grid", "sigma_px") if k in settings})

    LeRobotSingleDataset.get_step_data = get_step_data_with_key
    LeRobotSingleDataset._pack_sample = pack_with_plan
    LeRobotSingleDataset._plan_hooked = True


def _load_state(dataset, settings) -> dict:
    path = str(dataset.dataset_path)
    cf = CF_TASK_IN_PATH.search(path) if settings.get("cf_table") else None  # AFFO-66; absent: as before
    if cf:  # a counterfactual bundle: its own table of category-level labels
        task = cf.group(1)
        table = PlanTable(Path(settings["cf_table"]), [task])
        return {"task": task, "calls": 0, "cameras": load_cameras(), "table": table}
    found = TASK_IN_PATH.search(path)
    human = "/mg/" not in path and found is not None
    task = found.group(1) if found else ""
    tasks = [task] if human else []  # MimicGen folders have no labels: an empty table gives them no plan
    return {"task": task, "calls": 0, "cameras": load_cameras(), "table": PlanTable(Path(settings["table"]), tasks)}
