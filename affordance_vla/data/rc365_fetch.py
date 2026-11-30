"""List, size and download RoboCasa365 LeRobot demo bundles from the official Box links (CPU + network only).

One implementation for the server (all splits) and the Mac (8 tasks): the links come from RoboCasa's own
`box_links_ds.json`, sizes are read with one range request per link, bundles are fetched with resumable curl, at
most `--jobs` (<= 4) at a time, and unpacked to `<root>/v1.0/<key dir>/lerobot` (the registry's own layout).
Nothing that already exists is overwritten: a bundle with a `lerobot` folder is skipped.

    python -m affordance_vla.data.rc365_fetch list  [filters] [--manifest FILE]
    python -m affordance_vla.data.rc365_fetch fetch [filters] [--dry-run] [--max-gb N] [--min-free-frac F]
Filters: --split pretrain|target|all  --category atomic|composite|all  --source human|mg|all  [TASK ...]|--all
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

BOX_STATIC = "https://utexas.box.com/shared/static"
MAX_JOBS = 4
GB = 1e9


@dataclass(frozen=True)
class Bundle:
    key: str       # e.g. pretrain/atomic/TurnOffStove/20250819/lerobot.tar  (mg bundles: .../mg/demo/<stamp>/...)
    url: str
    split: str
    category: str
    task: str
    source: str    # human | mg
    size: int = 0  # bytes, 0 = not measured yet


def default_links_path() -> Path:
    if os.environ.get("RC365_LINKS"):
        return Path(os.environ["RC365_LINKS"])
    import robocasa  # the installed checkout carries the registry of links
    return Path(robocasa.__path__[0]) / "models/assets/box_links/box_links_ds.json"


def default_root() -> Path:
    if os.environ.get("RC365_DATA_ROOT"):
        return Path(os.environ["RC365_DATA_ROOT"])
    from robocasa.macros import DATASET_BASE_PATH
    return Path(DATASET_BASE_PATH)


def load_bundles(links: dict[str, str]) -> list[Bundle]:
    out = []
    for key, share in sorted(links.items()):
        split, category, task = key.split("/")[:3]
        url = f"{BOX_STATIC}/{share.rstrip('/').split('/')[-1]}.tar"
        out.append(Bundle(key, url, split, category, task, "mg" if "/mg/" in key else "human"))
    return out


def select(bundles, split="all", category="all", source="all", tasks=()) -> list[Bundle]:
    return [b for b in bundles
            if split in ("all", b.split) and category in ("all", b.category) and source in ("all", b.source)
            and (not tasks or b.task in tasks)]


def remote_size(url: str) -> int:
    """Size in bytes from a one-byte range request (Box answers with Content-Range)."""
    head = subprocess.run(["curl", "-sL", "--max-time", "60", "--retry", "3", "-r", "0-0", "-D", "-", "-o",
                           os.devnull, url], capture_output=True, text=True).stdout
    ranges = [ln for ln in head.splitlines() if ln.lower().startswith("content-range")]
    if not ranges:
        raise RuntimeError(f"no Content-Range from {url}")
    return int(ranges[-1].split("/")[-1])


def with_sizes(bundles: list[Bundle], cache: dict[str, int], jobs: int = MAX_JOBS) -> list[Bundle]:
    todo = [b for b in bundles if b.key not in cache]
    with ThreadPoolExecutor(min(jobs, MAX_JOBS)) as ex:
        for b, size in zip(todo, ex.map(lambda b: remote_size(b.url), todo)):
            cache[b.key] = size
    return [Bundle(**{**asdict(b), "size": cache[b.key]}) for b in bundles]


def dest_dir(root: Path, b: Bundle) -> Path:
    return root / "v1.0" / Path(b.key).parent


def summarise(bundles: list[Bundle], root: Path) -> list[dict]:
    rows: dict[tuple, dict] = {}
    for b in bundles:
        r = rows.setdefault((b.split, b.category, b.source), dict(split=b.split, category=b.category,
                                                                  source=b.source, bundles=0, gb=0.0, have_gb=0.0))
        r["bundles"] += 1
        r["gb"] += b.size / GB
        r["have_gb"] += b.size / GB if (dest_dir(root, b) / "lerobot").is_dir() else 0.0
    return list(rows.values())


def budget_ok(todo_bytes: int, free_bytes: int, total_bytes: int, max_gb: float, min_free_frac: float) -> str:
    """'' if the download fits both limits, else the reason it does not."""
    if todo_bytes / GB > max_gb:
        return f"to download {todo_bytes / GB:.0f} GB exceeds --max-gb {max_gb:g}"
    left = (free_bytes - todo_bytes) / total_bytes
    if left < min_free_frac:
        return f"only {left:.1%} of the disk would stay free (< {min_free_frac:.0%})"
    return ""


def download(b: Bundle, root: Path) -> None:
    dest = dest_dir(root, b)
    if (dest / "lerobot").is_dir():
        print(f"skip {b.key} (exists)", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    tar = dest / "lerobot.tar"
    subprocess.run(["curl", "-fL", "--retry", "8", "--retry-delay", "10", "-C", "-", "-o", str(tar), b.url],
                   check=True)
    if tar.stat().st_size != b.size:
        raise RuntimeError(f"{tar}: {tar.stat().st_size} != {b.size}")
    with tarfile.open(tar) as t:
        t.extractall(dest)
    tar.unlink()
    print(f"done {b.key} {b.size / GB:.2f} GB", flush=True)


def try_download(b: Bundle, root: Path) -> bool:
    """download(), but one failed bundle (network, size mismatch) does not stop the others."""
    try:
        download(b, root)
        return True
    except (subprocess.CalledProcessError, RuntimeError, tarfile.TarError, OSError) as error:
        print(f"failed {b.key}: {error}", flush=True)
        return False


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["list", "fetch"])
    p.add_argument("tasks", nargs="*", help="task names; with --all, none")
    p.add_argument("--split", default="target", choices=["pretrain", "target", "all"])
    p.add_argument("--category", default="all", choices=["atomic", "composite", "all"])
    p.add_argument("--source", default="human", choices=["human", "mg", "all"])
    p.add_argument("--all", action="store_true", help="every task, both splits, both sources")
    p.add_argument("--root", type=Path, help="dataset root (default: RoboCasa's DATASET_BASE_PATH)")
    p.add_argument("--links", type=Path, help="box_links_ds.json (default: the installed RoboCasa)")
    p.add_argument("--manifest", type=Path, help="write the sized list here (json); reused as size cache")
    p.add_argument("--dry-run", action="store_true", help="fetch: report sizes and the budget, download nothing")
    p.add_argument("--max-gb", type=float, default=float("inf"), help="refuse if the bytes still to fetch exceed it")
    p.add_argument("--min-free-frac", type=float, default=0.10, help="keep this fraction of the disk free")
    p.add_argument("--jobs", type=int, default=2, help=f"parallel downloads, at most {MAX_JOBS}")
    return p


def main(argv=None) -> int:
    a = _parser().parse_intermixed_args(argv)  # task names may come after the options
    if a.all:
        a.split, a.category, a.source, a.tasks = "all", "all", "all", []
    root = a.root or default_root()
    links = json.load(open(a.links or default_links_path()))
    chosen = select(load_bundles(links), a.split, a.category, a.source, tuple(a.tasks))
    missing = set(a.tasks) - {b.task for b in chosen}
    if missing:
        raise SystemExit(f"no bundle for {sorted(missing)} with split={a.split} source={a.source}")
    cache = {r["key"]: r["size"] for r in json.load(open(a.manifest)).get("bundles", [])} \
        if a.manifest and a.manifest.exists() else {}
    chosen = with_sizes(chosen, cache)
    if a.manifest:
        a.manifest.parent.mkdir(parents=True, exist_ok=True)
        a.manifest.write_text(json.dumps({"root": str(root), "bundles": [asdict(b) for b in chosen]}, indent=1))
    for r in summarise(chosen, root):
        print("{split:9s}{category:10s}{source:6s}{bundles:4d} bundles {gb:9.1f} GB  (already on disk {have_gb:.1f} GB)"
              .format(**r))
    todo = [b for b in chosen if not (dest_dir(root, b) / "lerobot").is_dir()]
    todo_bytes = sum(b.size for b in todo)
    print(f"TOTAL {sum(b.size for b in chosen) / GB:.1f} GB; to download {todo_bytes / GB:.1f} GB "
          f"in {len(todo)} bundles", flush=True)
    if a.action == "list" or a.dry_run:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(root)
    why = budget_ok(todo_bytes, usage.free, usage.total, a.max_gb, a.min_free_frac)
    if why:
        raise SystemExit(f"not downloading: {why}")
    with ThreadPoolExecutor(min(a.jobs, MAX_JOBS)) as ex:
        failed = [b.key for b, ok in zip(todo, ex.map(lambda b: try_download(b, root), todo)) if not ok]
    if failed:
        print(f"FAILED {len(failed)} bundles (run the same command again to resume): {failed}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
