"""Templates, the decoded record's provenance, T1 compatibility, and the import-isolation test (S1-1)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from affordance_vla.affordance import record as rec
from affordance_vla.affordance.decode import decode_maps
from affordance_vla.affordance.templates import axis_from_rule, fit_templates, record_from_candidates
from tests.affordance.synth import HANDLE, scene

REPO = Path(__file__).resolve().parents[2]
T1_EP43 = Path(__file__).parent / "data" / "t1_ep0043_record.json"


def truth(kind, approach, axis, sign=1.0, width=0.08, joint="slide", q_end=0.3):
    g = rec.Grasp(
        "g",
        kind,
        [1, 0, 1],
        approach,
        np.cross(approach, [0, 0, 1.0]) if abs(approach[2]) < 0.9 else [1, 0, 0],
        width,
        0.03,
    )
    mo = rec.Motion(joint, "j", axis, [1, 0, 1], sign, 0.0, q_end, [0.0, 0.5])
    return rec.Record(rec.Part("p", kind, "base"), [g], mo, frame="base")


def test_template_fits_the_axis_rule_and_the_medians():
    # drawers open toward the robot: the signed axis is minus the approach direction; widths 0.07 / 0.09
    rs = [
        truth("drawer_handle", [1, 0, 0], [-1, 0, 0], width=w, q_end=q)
        for w, q in ((0.07, 0.3), (0.09, 0.4), (0.08, 0.35))
    ]
    t = fit_templates(rs)["drawer_handle"]
    assert t["width"] == pytest.approx(0.08) and t["motion"]["travel"] == pytest.approx(0.35)
    assert t["motion"]["axis_rule"] == "-a" and t["motion"]["joint_type"] == "slide"
    assert np.allclose(axis_from_rule("-a", np.array([0.0, 1.0, 0.0])), [0, -1, 0])


def test_decoded_record_names_the_source_of_every_field():
    tpl = fit_templates([truth("drawer_handle", [1, 0, 0], [-1, 0, 0])])
    [r] = record_from_candidates(decode_maps(scene([HANDLE])), tpl, {"scene": "synthetic"})
    assert r.frame == "base" and r.part.source == "estimate" and r.part.role == "drawer_handle"
    assert r.provenance["point"].startswith("map:") and r.provenance["width"] == "template:drawer_handle"
    assert r.provenance["motion.point"].startswith("not in the map")
    assert r.decode_log[0]["peaks"][0]["score"] > 0.9 and r.decode_log[0]["rules"]["closing"]
    assert np.allclose(r.motion.axis, [-1, 0, 0], atol=0.02)
    again = rec.Record.from_dict(r.to_dict())
    assert again == r


def test_object_records_have_no_motion():
    obj = dict(HANDLE, kind="object:mug")
    tpl = fit_templates(
        [
            rec.Record(
                rec.Part("o", "object:mug", "base"),
                [rec.Grasp("g", "x", [1, 0, 1], [1, 0, 0], [0, 0, 1], 0.08, 0.04)],
                None,
                frame="base",
            )
        ]
    )
    [r] = record_from_candidates(decode_maps(scene([obj])), tpl)
    assert r.motion is None and "motion.axis" not in r.provenance


@pytest.mark.skipif(not T1_EP43.exists(), reason="fixture copy of the T1 episode 43 record")
def test_the_t1_episode_43_record_loads_unchanged():
    before = T1_EP43.read_bytes()
    r = rec.Record.from_dict(json.loads(before)["record"])
    assert (
        r.part.model == "CabinetHandle027"
        and r.frame == "part"
        and r.provenance == {}
        and r.motion.joint_type == "slide"
    )
    assert [g.id for g in r.grasps][0] == "g1" and r.feasibility and r.selected
    assert T1_EP43.read_bytes() == before


def test_importing_the_module_loads_no_simulator_or_vla():
    code = (
        "import sys, affordance_vla.affordance\n"
        "import affordance_vla.affordance.metrics, affordance_vla.affordance.overlay\n"
        "import affordance_vla.affordance.io, affordance_vla.affordance.templates\n"
        "banned = ('starVLA', 'starvla', 'robosuite', 'robocasa', 'mujoco', 'torch', 'libero')\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in banned]\n"
        "print(bad)\n"
        "sys.exit(1 if bad else 0)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
