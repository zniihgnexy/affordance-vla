"""Do the Mac clone, GitHub and the server hold the same `main`? Read-only: nothing is fetched, pulled or changed.

The three commits come from the Mac clone's local `main` branch, `git ls-remote` on GitHub, and `git rev-parse main` in
the server's working copy over ssh. Uncommitted changes of the Mac clone and of the server's working copy are listed as
git reports them, and the `agent/*` branches on GitHub that are not yet in `main` are counted with GitHub's compare API
(`gh api`), so no object is fetched into any clone.
"""

from __future__ import annotations

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=25")
PRIVATE_FILES = ("RESEARCH_PROPOSAL.md",)  # the project lead's own edits in the Mac clone: listed, never touched


def run(command: list[str], timeout: int = 90) -> str:
    done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(command[:4])} ... failed ({done.returncode}): {done.stderr.strip()[:200]}")
    return done.stdout


def git(clone: Path, *args: str) -> str:
    return run(["git", "-C", str(clone), *args])


def remote_repo(clone: Path) -> str:
    """`owner/name` of the clone's origin (github.com)."""
    match = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", git(clone, "remote", "get-url", "origin").strip())
    if not match:
        raise RuntimeError("origin is not a github.com remote")
    return match.group(1)


@dataclass(frozen=True)
class Side:
    label: str
    where: str
    main: str | None  # commit of main, None when it could not be read
    branch: str | None = None
    changes: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class Report:
    sides: tuple[Side, ...]
    unmerged: tuple[tuple[str, str], ...] = ()  # (branch, "N ahead of main" / "unknown")
    notes: list[str] = field(default_factory=list)

    @property
    def same_main(self) -> bool:
        commits = {side.main for side in self.sides}
        return len(commits) == 1 and None not in commits


def mac_side(clone: Path) -> Side:
    try:
        main = git(clone, "rev-parse", "refs/heads/main").strip()
        branch = git(clone, "branch", "--show-current").strip() or "(detached)"
        changes = tuple(line for line in git(clone, "status", "--porcelain").splitlines())
        return Side("Mac clone", str(clone), main, branch, changes)
    except (RuntimeError, subprocess.SubprocessError) as error:
        return Side("Mac clone", str(clone), None, error=str(error))


def github_side(clone: Path) -> Side:
    try:
        line = git(clone, "ls-remote", "origin", "refs/heads/main").split()
        return Side("GitHub", f"{remote_repo(clone)} main", line[0] if line else None)
    except (RuntimeError, subprocess.SubprocessError) as error:
        return Side("GitHub", "origin", None, error=str(error))


def server_side(server: str, path: str) -> Side:
    script = f"cd {path} && git rev-parse refs/heads/main && git branch --show-current && git status --porcelain"
    try:
        lines = run(["ssh", *SSH_OPTIONS, server, script]).splitlines()
        return Side("server", f"{server}:{path}", lines[0].strip(), lines[1].strip() or "(detached)", tuple(lines[2:]))
    except (RuntimeError, subprocess.SubprocessError) as error:
        return Side("server", f"{server}:{path}", None, error=str(error))


def unmerged_branches(clone: Path, pattern: str = "refs/heads/agent/*") -> tuple[tuple[str, str], ...]:
    """GitHub's `agent/*` branches with commits that `main` does not have: (name, how many ahead of main)."""
    try:
        heads = [line.split()[1].removeprefix("refs/heads/") for line in
                 git(clone, "ls-remote", "--heads", "origin", pattern).splitlines()]
        repo = remote_repo(clone)
    except (RuntimeError, subprocess.SubprocessError):
        return (("(could not list the branches on GitHub)", "unknown"),)

    def ahead(branch: str) -> tuple[str, int | None]:
        try:
            out = run(["gh", "api", f"repos/{repo}/compare/main...{branch}", "--jq", ".ahead_by"], timeout=60)
            return branch, int(out.strip())
        except (RuntimeError, ValueError, subprocess.SubprocessError, FileNotFoundError):
            return branch, None

    with ThreadPoolExecutor(max_workers=6) as pool:
        counts = list(pool.map(ahead, sorted(heads)))
    return tuple((b, "unknown (gh compare failed)" if n is None else f"{n} commit(s) ahead of main")
                 for b, n in counts if n != 0)


def collect(clone: Path, server: str, server_path: str) -> Report:
    with ThreadPoolExecutor(max_workers=3) as pool:
        mac, hub, srv = (pool.submit(f) for f in (lambda: mac_side(clone), lambda: github_side(clone),
                                                  lambda: server_side(server, server_path)))
        sides = (mac.result(), hub.result(), srv.result())
    return Report(sides, unmerged_branches(clone))


def render(report: Report) -> str:
    out = ["== main"]
    for side in report.sides:
        tag = f"  (branch {side.branch})" if side.branch else ""
        out.append(f"  {side.label:10s} {(side.main or 'unreadable')[:10]:11s} {side.where}{tag}"
                   + (f"   [{side.error}]" if side.error else ""))
    out.append("  -> the three are the same" if report.same_main else "  -> NOT the same (or one side unreadable)")
    out.append("== uncommitted changes (listed, not touched)")
    for side in report.sides[::2]:
        if side.error:
            out.append(f"  {side.label}: unreadable")
        elif not side.changes:
            out.append(f"  {side.label}: none")
        else:
            out += [f"  {side.label}: {line}" + ("   <- the project lead's own, not touched"
                                                if side.label == "Mac clone" and line[3:] in PRIVATE_FILES else "")
                    for line in side.changes]
    out.append("== agent/* branches on GitHub with commits that main does not have")
    out += [f"  {b}: {n}" for b, n in report.unmerged] or ["  none"]
    return "\n".join(out)


def as_json(report: Report) -> str:
    return json.dumps({"same_main": report.same_main, "sides": [side.__dict__ for side in report.sides],
                       "unmerged": dict(report.unmerged)}, indent=1)
