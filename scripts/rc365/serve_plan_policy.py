"""starVLA's policy server (deployment/model_server/server_policy.py) with the AFFO-20 plan interface in the model.

Needed for a route A checkpoint: the merged run folder's `config.yaml` says `framework.plan.mode: A`, the stock
server would build a model without `plan_interface` and refuse the checkpoint's keys. Same arguments as the stock
server;
run from the starVLA checkout (scripts/rc365/eval_policy.py does):

  python scripts/rc365/serve_plan_policy.py --ckpt_path <merged steps_N_pytorch_model.pt> --port 5600 --use_bf16
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_plan_launcher import patch_plan  # noqa: E402

if __name__ == "__main__":
    patch_plan(loader_hook=False)
    sys.argv[0] = "deployment/model_server/server_policy.py"
    runpy.run_path("deployment/model_server/server_policy.py", run_name="__main__")
