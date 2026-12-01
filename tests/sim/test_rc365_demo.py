from affordance_vla.sim import rc365_demo as demo


def test_list_demos_reports_split_task_and_episode_count(tmp_path):
    lerobot = tmp_path / "v1.0/pretrain/atomic/OpenDrawer/20250819/lerobot"
    for ep in range(3):
        (lerobot / f"extras/episode_{ep:06d}").mkdir(parents=True)
    rows = demo.list_demos(tmp_path)
    assert [(r["split"], r["task"], r["episodes"]) for r in rows] == [("pretrain", "OpenDrawer", 3)]


def test_list_demos_of_an_empty_root_is_empty(tmp_path):
    assert demo.list_demos(tmp_path) == []


def test_resolve_root_prefers_the_config_then_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RC365_DATA", str(tmp_path / "env"))
    assert demo.resolve_root({"data_root": str(tmp_path / "cfg")}) == tmp_path / "cfg"
    assert demo.resolve_root({}) == tmp_path / "env"
