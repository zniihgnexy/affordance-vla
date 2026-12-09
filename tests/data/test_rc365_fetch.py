from pathlib import Path

from affordance_vla.data import rc365_fetch as f

LINKS = {
    "pretrain/atomic/TurnOffStove/20250819/lerobot.tar": "https://utexas.box.com/s/aaa",
    "pretrain/atomic/TurnOffStove/20250819/mg/demo/2025-08-21-10-12-48/lerobot.tar": "https://utexas.box.com/s/bbb",
    "target/atomic/TurnOffStove/20250812/lerobot.tar": "https://utexas.box.com/s/ccc",
    "target/composite/PrepareCoffee/20250801/lerobot.tar": "https://utexas.box.com/s/ddd",
}


def test_load_bundles_reads_split_category_task_and_source():
    bundles = {b.key: b for b in f.load_bundles(LINKS)}
    mg = bundles["pretrain/atomic/TurnOffStove/20250819/mg/demo/2025-08-21-10-12-48/lerobot.tar"]
    assert (mg.split, mg.category, mg.task, mg.source) == ("pretrain", "atomic", "TurnOffStove", "mg")
    assert mg.url == "https://utexas.box.com/shared/static/bbb.tar"
    assert bundles["target/composite/PrepareCoffee/20250801/lerobot.tar"].source == "human"


def test_select_filters_by_split_source_and_task():
    bundles = f.load_bundles(LINKS)
    assert len(f.select(bundles, "all", "all", "all")) == 4
    assert [b.key for b in f.select(bundles, "pretrain", "all", "human")] == [
        "pretrain/atomic/TurnOffStove/20250819/lerobot.tar"]
    assert len(f.select(bundles, "all", "all", "all", ("PrepareCoffee",))) == 1


def test_dest_dir_follows_the_registry_layout():
    b = f.load_bundles(LINKS)[1]
    expected = Path("/r/v1.0/pretrain/atomic/TurnOffStove/20250819/mg/demo/2025-08-21-10-12-48")
    assert f.dest_dir(Path("/r"), b) == expected


def test_budget_ok_checks_size_and_free_fraction():
    tb = 10**12
    assert f.budget_ok(tb, 6 * tb, 40 * tb, 1500, 0.10) == ""
    assert "exceeds --max-gb" in f.budget_ok(2 * tb, 6 * tb, 40 * tb, 1500, 0.10)
    assert "would stay free" in f.budget_ok(3 * tb, 6 * tb, 40 * tb, 5000, 0.10)


def test_summarise_counts_what_is_already_on_disk(tmp_path):
    bundles = [f.Bundle(**{**b.__dict__, "size": 2_000_000_000}) for b in f.load_bundles(LINKS)[:2]]
    (f.dest_dir(tmp_path, bundles[0]) / "lerobot").mkdir(parents=True)
    rows = {(r["source"]): r for r in f.summarise(bundles, tmp_path)}
    assert rows["human"]["have_gb"] == 2.0 and rows["mg"]["have_gb"] == 0.0


def test_task_names_may_follow_the_options():
    argv = ["fetch", "--split", "pretrain", "--jobs", "3", "OpenDrawer", "TurnOffStove"]
    args = f._parser().parse_intermixed_args(argv)
    assert args.tasks == ["OpenDrawer", "TurnOffStove"] and args.split == "pretrain"
