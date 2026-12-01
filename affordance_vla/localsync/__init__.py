"""Keep the Mac in step with the server: the check that Mac, GitHub and server hold the same `main` (`status`) and the
pull of the server's small results into the Mac's `runs/` (`fetch`). Both are read-only on the server."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def main_clone(repo: Path) -> Path:
    """The main clone that `repo` (maybe a task worktree) belongs to: where git-ignored runs/ and data/ live."""
    if os.environ.get("RC365_MAIN"):
        return Path(os.environ["RC365_MAIN"])
    done = subprocess.run(["git", "-C", str(repo), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                          capture_output=True, text=True)
    return Path(done.stdout.strip()).parent if done.returncode == 0 and done.stdout.strip() else repo
