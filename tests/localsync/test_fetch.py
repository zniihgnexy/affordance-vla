from pathlib import Path

import pytest

from affordance_vla.config import load_config
from affordance_vla.localsync import fetch

REPO = Path(__file__).resolve().parents[2]
MB = fetch.MB


@pytest.fixture(scope="module")
def rules() -> fetch.Rules:
    return fetch.Rules.from_config(load_config(REPO / "configs/local/fetch_results.yaml"))


@pytest.mark.parametrize(
    "rel, size, wanted",
    [
        ("exp/summary.json", 1_000, True),
        ("exp/episodes.jsonl", 5 * MB, True),
        ("exp/video/ep0.mp4", 19 * MB, True),
        ("exp/video/ep0.mp4", 21 * MB, False),  # a video over 20 MB
        ("exp/model.pt", 1_000, False),  # a checkpoint, however small
        ("exp/checkpoints/step_10/config.json", 1_000, False),  # inside a checkpoint folder
        ("exp/checkpoint-500/trainer_state.json", 1_000, False),
        ("plan_following/dataset10/offsets.json", 1_000, False),  # a dataset folder
        ("exp/logs/out.npz", 1_000, False),  # arrays outside states/ stay on the server
        ("exp/notes.xyz", 10, False),  # a type that is not listed
        ("eval/states/OpenDrawer_A_true_000/states.npz", 30 * MB, True),  # recorded rollouts: any type, own limit
        ("eval/states/OpenDrawer_A_true_000/actions.npy", 1_000, True),
        ("eval/states/OpenDrawer_A_true_000/states.npz", 101 * MB, False),
    ],
)
def test_decide_pulls_only_small_records_and_recorded_states(rules, rel, size, wanted):
    assert (fetch.decide(rel, size, rules) is None) is wanted


def test_decide_names_a_reason_for_every_refusal(rules):
    assert fetch.decide("a/b.pt", 1, rules) == "checkpoint, array or dataset type"
    assert fetch.decide("a/b.json", 99 * MB, rules) == "over the size limit"
    assert fetch.decide("a/checkpoints/b.json", 1, rules) == "excluded folder"


def test_parse_listing_skips_malformed_lines():
    assert fetch.parse_listing("12\ta/b.json\nnot a line\n7\tc.txt\n\n") == [("a/b.json", 12), ("c.txt", 7)]


def test_plan_skips_files_already_here_and_refetches_changed_ones(rules, tmp_path):
    (tmp_path / "exp").mkdir()
    (tmp_path / "exp/same.json").write_bytes(b"x" * 10)
    (tmp_path / "exp/grown.jsonl").write_bytes(b"x" * 10)
    listing = [("exp/same.json", 10), ("exp/grown.jsonl", 25), ("exp/new.csv", 3), ("exp/weights.pt", 9)]
    plan = fetch.make_plan(listing, tmp_path, rules)
    assert [rel for rel, _ in plan.to_fetch] == ["exp/grown.jsonl", "exp/new.csv"]
    assert plan.already_here == 1
    assert plan.left_out == {"checkpoint, array or dataset type": 1}
    assert plan.total_bytes == 28


def test_a_second_plan_over_an_unchanged_server_fetches_nothing(rules, tmp_path):
    listing = [("exp/a.json", 4), ("exp/b.png", 6)]
    for rel, size in listing:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"x" * size)
    plan = fetch.make_plan(listing, tmp_path, rules)
    assert plan.to_fetch == () and plan.already_here == 2


def test_describe_reports_counts_and_reasons(rules, tmp_path):
    plan = fetch.make_plan([("a.json", 2 * MB), ("m.pt", 5 * fetch.GB)], tmp_path, rules)
    text = fetch.describe(plan, 2)
    for part in ("to fetch:", "2.00 MB", "5.00 GB", "checkpoint, array or dataset type"):
        assert part in text


def test_transfer_never_asks_rsync_to_delete(rules, tmp_path, monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        seen["names"] = Path(command[command.index("--files-from") + 1]).read_text()

        class Done:
            returncode = 0

        return Done()

    monkeypatch.setattr(fetch.subprocess, "run", fake_run)
    plan = fetch.make_plan([("exp/a.json", 1)], tmp_path / "runs", rules)
    assert fetch.transfer("estar", "/w/runs", tmp_path / "runs", plan) == 0
    assert not any(arg.startswith("--delete") for arg in seen["command"])
    assert seen["names"] == "exp/a.json\n"
