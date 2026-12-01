"""Pull the small results of the server's `runs/` (NAS work dir) into this Mac's `runs/`.

What is pulled is set by `configs/local/fetch_results.yaml`: records and logs (json, jsonl, csv, md, txt, log, yaml),
images and videos up to `max_file_mb`, and everything under a `states/` folder (the simulator states AFFO-20's
evaluation records, up to `states.max_file_mb` per file). Checkpoints, datasets and every other file over the limit
stay on the server. Files that are already here with the same size are not sent again; nothing on the Mac is ever
deleted.

    bash scripts/local/fetch_results.sh --dry-run     # count what would come, send nothing
    bash scripts/local/fetch_results.sh               # fetch it (refuses above `max_total_gb`; --allow-large)

The server is listed with one `find` over ssh (about 45 s on the NAS), the transfer is one `rsync --files-from`.
"""

from __future__ import annotations

import fnmatch
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MB, GB = 1024**2, 1024**3
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "-o", "ServerAliveInterval=15")


@dataclass(frozen=True)
class Rules:
    include_extensions: frozenset[str]
    exclude_extensions: frozenset[str]
    exclude_dirs: tuple[str, ...]
    max_file_bytes: int
    states_dir: str
    states_max_bytes: int

    @classmethod
    def from_config(cls, config: dict) -> "Rules":
        states = config["states"]
        return cls(
            include_extensions=frozenset(e.lower() for e in config["include_extensions"]),
            exclude_extensions=frozenset(e.lower() for e in config["exclude_extensions"]),
            exclude_dirs=tuple(config["exclude_dirs"]),
            max_file_bytes=int(config["max_file_mb"] * MB),
            states_dir=states["dir_name"],
            states_max_bytes=int(states["max_file_mb"] * MB),
        )


def decide(rel: str, size: int, rules: Rules) -> str | None:
    """Why this server file is NOT pulled (a short reason), or None when it is wanted. `rel` is relative to runs/."""
    parts = PurePosixPath(rel).parts
    folders = parts[:-1]
    for folder in folders:
        if any(fnmatch.fnmatch(folder, pattern) for pattern in rules.exclude_dirs):
            return "excluded folder"
    extension = PurePosixPath(rel).suffix.lstrip(".").lower()
    if rules.states_dir in folders:  # the states of recorded rollouts: any file type, their own size limit
        return None if size <= rules.states_max_bytes else "states file over the limit"
    if extension in rules.exclude_extensions:
        return "checkpoint, array or dataset type"
    if extension not in rules.include_extensions:
        return "type not listed"
    return None if size <= rules.max_file_bytes else "over the size limit"


def parse_listing(text: str) -> list[tuple[str, int]]:
    """(path relative to runs/, size) of every line `size<TAB>path` of the server's `find -printf`."""
    out = []
    for line in text.splitlines():
        size, _, rel = line.partition("\t")
        if rel and size.isdigit():
            out.append((rel, int(size)))
    return out


def list_server(server: str, remote_runs: str) -> list[tuple[str, int]]:
    """Every regular file under the server's runs folder: one ssh, one `find`."""
    command = f"cd {remote_runs} && find . -type f -printf '%s\\t%P\\n' 2>/dev/null"
    done = subprocess.run(["ssh", *SSH_OPTIONS, server, command], capture_output=True, text=True, timeout=900)
    if done.returncode not in (0, 1):  # find exits 1 when some folder cannot be read; the rest is still listed
        raise RuntimeError(f"listing {server}:{remote_runs} failed ({done.returncode}): {done.stderr.strip()[:300]}")
    return parse_listing(done.stdout)


@dataclass(frozen=True)
class Plan:
    to_fetch: tuple[tuple[str, int], ...]
    already_here: int
    left_out: dict[str, int]  # reason -> number of server files
    left_out_bytes: int

    @property
    def total_bytes(self) -> int:
        return sum(size for _, size in self.to_fetch)


def make_plan(listing: list[tuple[str, int]], local_runs: Path, rules: Rules) -> Plan:
    """Split the server's files into: to fetch (wanted, missing here or of another size), already here, left out."""
    fetch, here, left_out, left_bytes = [], 0, {}, 0
    for rel, size in listing:
        reason = decide(rel, size, rules)
        if reason:
            left_out[reason] = left_out.get(reason, 0) + 1
            left_bytes += size
            continue
        target = local_runs / rel
        if target.is_file() and target.stat().st_size == size:
            here += 1
        else:
            fetch.append((rel, size))
    return Plan(tuple(fetch), here, left_out, left_bytes)


def describe(plan: Plan, server_files: int) -> str:
    """The dry-run report: how many files and bytes come, how many are here already, why the rest stays."""
    lines = [f"server runs/: {server_files} files",
             f"  to fetch:      {len(plan.to_fetch):6d} files, {plan.total_bytes / MB:9.2f} MB",
             f"  already here:  {plan.already_here:6d} files (same size)",
             f"  left out:      {sum(plan.left_out.values()):6d} files, {plan.left_out_bytes / GB:9.2f} GB"]
    lines += [f"      {count:6d}  {reason}" for reason, count in sorted(plan.left_out.items(), key=lambda kv: -kv[1])]
    return "\n".join(lines)


def transfer(server: str, remote_runs: str, local_runs: Path, plan: Plan) -> int:
    """rsync the planned files into `local_runs` (no --delete: nothing here is removed); returns rsync's exit code."""
    local_runs.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
        handle.write("\n".join(rel for rel, _ in plan.to_fetch) + "\n")
        names = handle.name
    try:
        command = ["rsync", "-rt", "--partial", "--files-from", names, "-e", " ".join(("ssh", *SSH_OPTIONS)),
                   f"{server}:{remote_runs}/", f"{local_runs}/"]
        return subprocess.run(command).returncode
    finally:
        Path(names).unlink(missing_ok=True)
