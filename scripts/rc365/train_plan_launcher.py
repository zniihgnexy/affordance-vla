"""Run starVLA's train_starvla.py as train_lora_launcher.py does (LoRA on the language model), plus the AFFO-20 plan
hooks (starVLA itself is not changed):

  * `framework.plan.mode: A` adds the plan embedding (affordance_vla/heads/rc365_plan_interface.py) as
    `model.plan_interface` after the model and its adapters are built; the module starts at zero, so the
    model equals the base until it trains;
  * `framework.plan.mode: F | M` (AFFO-55, S2-2) adds the FiLM or the map-token interface instead
    (affordance_vla/heads/rc365_injection.py), also as `model.plan_interface`, also zero at the start;
  * env `SCHEDULE_STEPS` (AFFO-55): the learning-rate schedule runs over this many steps whatever `max_train_steps`
    is, so a run stopped at 4000 steps sits on the 12000-step schedule of AFFO-20 (unset: the stock behaviour);
  * `datasets.vla_data.plan` (mode A or D, table, p_moved, p_other, seed) makes the loader give each labelled sample a
    plan, moved or not, with the actions rewritten (affordance_vla/training/rc365_plan_hooks.py).
    Absent: the stock loader.

Usage (under `accelerate launch`): python train_plan_launcher.py <train_starvla.py> [its arguments]
"""
from __future__ import annotations

import atexit
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lora_launcher as lora  # noqa: E402

from affordance_vla.heads.rc365_plan_interface import attach_interface  # noqa: E402
from affordance_vla.training.rc365_plan_hooks import install_loader_hook  # noqa: E402


def patch_plan(loader_hook: bool = True) -> None:
    import starVLA.model.framework.base_framework as base_framework

    build_framework = base_framework.build_framework

    def build_with_plan(cfg):
        model = build_framework(cfg)
        plan = cfg.framework.get("plan")
        if plan and plan.get("mode") == "A":
            hidden = int(model.config.framework.action_model.action_hidden_dim)
            attach_interface(model, hidden)
            print(f"plan interface (route A): hidden {hidden}, "
                  f"{sum(p.numel() for p in model.plan_interface.parameters()) / 1e6:.2f} M parameters", flush=True)
        elif plan and plan.get("mode") in ("F", "M"):
            from affordance_vla.heads.rc365_injection import attach_injection

            hidden = int(model.config.framework.action_model.action_hidden_dim)
            attach_injection(model, plan["mode"], hidden, dict(plan))
            print(f"plan interface (route {plan['mode']}): hidden {hidden}, "
                  f"{sum(p.numel() for p in model.plan_interface.parameters()) / 1e6:.2f} M parameters", flush=True)
        return model

    base_framework.build_framework = build_with_plan
    if os.environ.get("SCHEDULE_STEPS"):
        import transformers

        get_scheduler = transformers.get_scheduler
        transformers.get_scheduler = lambda *a, **k: get_scheduler(
            *a, **{**k, "num_training_steps": int(os.environ["SCHEDULE_STEPS"])})
    if loader_hook:
        install_loader_hook()


if __name__ == "__main__":
    script, sys.argv = sys.argv[1], sys.argv[1:]
    lora.patch_starvla()
    patch_plan()
    atexit.register(lora._report_peak)
    runpy.run_path(script, run_name="__main__")
