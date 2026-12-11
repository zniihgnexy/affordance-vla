"""AFFO-60 (S3-2): the failure classes add up to the episodes, and the tree is the one in the issue."""

import numpy as np

from affordance_vla.analysis.s3_2_attribution import CLASSES, attribution, auroc, classify, paired


def row(task="OpenDrawer", index=0, success=False, err=0.01, first=0.01, conf=0.5, seed=1, true_gap=0.02):
    plan = {
        "pred_to_true_m": err,
        "first_event_to_pred_m": first,
        "distance_to_true": true_gap,
        "chosen": 0,
        "record": None if err is None else {"part": {"confidence": conf}, "decode_log": [{"confidence": conf}]},
    }
    return {"task": task, "index": index, "success": success, "seed": seed, "plan": plan}


def test_the_tree():
    assert classify(row(err=None)) == ("map_wrong", "nothing decoded")
    assert classify(row(err=0.25)) == ("map_wrong", "wrong target")
    assert classify(row(err=0.05, success=True)) == ("map_wrong", "position off")  # a wrong map that succeeded
    assert classify(row(first=0.08))[0] == "not_followed"
    assert classify(row(first=None))[0] == "not_followed"
    assert classify(row())[0] == "followed_failed"
    assert classify(row(success=True))[0] == "success"


def test_classes_add_up_overall_and_per_task():
    rows = [row(err=None), row(err=0.2, success=True), row(first=0.1, task="TurnOffStove"), row(success=True)]
    out = attribution(rows)
    assert sum(out["all"][c] for c in CLASSES) == out["all"]["n"] == 4
    assert sum(sum(t[c] for c in CLASSES) for t in out["by_task"].values()) == 4
    assert out["all"]["success_by_class"]["map_wrong"] == 1


def test_auroc_is_one_when_every_positive_scores_higher():
    assert auroc(np.array([0.1, 0.2, 0.9, 0.8]), np.array([False, False, True, True])) == 1.0
    assert auroc(np.array([1.0, 1.0]), np.array([True, False])) == 0.5
    assert auroc(np.array([1.0]), np.array([True])) is None


def test_paired_matches_by_task_and_index():
    new = [row(index=0, success=True), row(index=1, success=False), row(index=2, success=True)]
    ref = [row(index=0, success=True), row(index=1, success=True)]
    out = paired(new, ref)
    assert out["n"] == 2 and out["only_ref"] == 1 and out["both_success"] == 1 and out["seeds_equal"]
