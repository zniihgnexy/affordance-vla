"""S3-1 scripts: variant naming and plan selection of the edit inference, the reading rule, the closed-loop switches."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/rc365"))
from eval_policy import client_command  # noqa: E402
from s3_1_edit_infer import examples_for, variant_names  # noqa: E402
from s3_1_edit_report import reading  # noqa: E402

from affordance_vla.config import load_config  # noqa: E402


def test_variant_names_list_the_demonstrated_plan_then_every_field_real_and_controls():
    names = variant_names(["approach", "closing"], 2)
    assert names == ["demo", "approach_real", "approach_ctrl0", "approach_ctrl1", "closing_real", "closing_ctrl0",
                     "closing_ctrl1"]


def test_each_variant_gets_the_plan_of_its_edit():
    n, fields = 3, ["approach", "closing", "motion"]
    plan = np.arange(n * 3 * 3 * 21, dtype=np.float32).reshape(n, 3, 3, 21)
    snap = {"images": np.zeros((n, 3, 2, 2, 3), np.uint8), "plan_demo": np.zeros((n, 21), np.float32), "plan": plan}
    meta = [{"lang": "x"}] * n
    assert (examples_for(snap, meta, fields, "demo")[1]["plan"] == 0).all()
    assert np.array_equal(examples_for(snap, meta, fields, "closing_real")[2]["plan"], plan[2, 1, 0])
    assert np.array_equal(examples_for(snap, meta, fields, "motion_ctrl1")[0]["plan"], plan[0, 2, 2])


def test_the_reading_follows_the_thresholds_fixed_in_the_config():
    def block(gamma, low):
        return {"gamma": {"value": gamma}, "cosine": {"low": low}}
    assert reading(block(0.5, 0.2), 0.3, 0.1) == "heard"
    assert reading(block(0.2, 0.2), 0.3, 0.1) == "weak"
    assert reading(block(0.5, -0.1), 0.3, 0.1) == "not heard"
    assert reading(block(0.05, 0.2), 0.3, 0.1) == "not heard"
    assert reading(block(float("nan"), 0.2), 0.3, 0.1) == "undefined"


def test_pose_recording_is_a_switch_that_is_off_unless_the_config_asks():
    base = load_config(REPO / "configs/rc365/plan_eval_A.yaml")
    base["plan"]["stats"] = "x"
    cmd = lambda cfg: client_command(cfg, ("OpenDrawer", "A", 0, 5, "true"), 5600, Path("out"))  # noqa: E731
    assert "--record-pose" not in cmd(base)
    on = load_config(REPO / "configs/rc365/s3_1/eval.yaml")
    command = cmd(on)
    assert command[command.index("--record-pose") + 1] == "1" and on["episodes"] == 10 and on["clients"] == 12
