import os
import subprocess
from pathlib import Path

import pytest

from affordance_vla.localsync import status


@pytest.fixture(autouse=True)
def _no_inherited_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A git hook (e.g. pre-push run from a worktree) exports GIT_DIR and friends; inherited, they point the git
    commands here at the enclosing repository instead of the throwaway clone (seen 2026-12-07: `init` and `config`
    rewrote the shared bare repo's config and every linked worktree became "bare")."""
    for name in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(name)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def _clone(tmp_path: Path) -> Path:
    repo = tmp_path / "clone"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.org")
    _git(repo, "config", "user.name", "t")
    (repo / "a.txt").write_text("a")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "first")
    return repo


def test_mac_side_reports_main_branch_and_uncommitted_changes_without_touching_them(tmp_path):
    repo = _clone(tmp_path)
    (repo / "a.txt").write_text("changed")
    (repo / "new.txt").write_text("n")
    side = status.mac_side(repo)
    assert side.main == _git(repo, "rev-parse", "main") and side.branch == "main"
    assert sorted(side.changes) == [" M a.txt", "?? new.txt"]
    assert (repo / "a.txt").read_text() == "changed" and _git(repo, "status", "--porcelain")  # still dirty


def _report(*mains: str | None) -> status.Report:
    return status.Report(tuple(status.Side(f"s{i}", "x", m) for i, m in enumerate(mains)))


def test_same_main_needs_three_equal_readable_commits():
    assert _report("abc", "abc", "abc").same_main
    assert not _report("abc", "abc", "abd").same_main
    assert not _report("abc", "abc", None).same_main


def test_render_marks_the_project_leads_file_and_a_difference():
    mac = status.Side("Mac clone", "/c", "aaa", "main", (" M RESEARCH_PROPOSAL.md", " M other.py"))
    hub = status.Side("GitHub", "o/r main", "bbb")
    srv = status.Side("server", "estar:r", "bbb", "main", ())
    text = status.render(status.Report((mac, hub, srv), (("agent/x/affo-1", "2 commit(s) ahead of main"),)))
    assert "NOT the same" in text
    assert "RESEARCH_PROPOSAL.md   <- the project lead's own, not touched" in text
    assert "other.py" in text and "other.py   <-" not in text
    assert "server: none" in text and "agent/x/affo-1: 2 commit(s) ahead of main" in text
