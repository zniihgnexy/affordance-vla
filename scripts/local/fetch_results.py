"""Pull the server's small results (records, logs, images, short videos, recorded rollout states) into runs/ on the Mac.
Rules: configs/local/fetch_results.yaml. Start it with scripts/local/fetch_results.sh:
    bash scripts/local/fetch_results.sh --dry-run      # how many files and bytes would come; sends nothing
    bash scripts/local/fetch_results.sh                # fetch (refuses above max_total_gb unless --allow-large)
Nothing on the Mac is deleted; files already here with the same size are not sent again.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from affordance_vla.config import load_config  # noqa: E402
from affordance_vla.localsync import fetch, main_clone  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="report only")
    ap.add_argument("--allow-large", action="store_true", help="fetch even above max_total_gb")
    ap.add_argument("--config", type=Path, default=REPO / "configs/local/fetch_results.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    config = load_config(args.config, args.set)
    server = os.environ.get("SIM_SERVER", config["server"])
    work = os.environ.get("W_REMOTE", config["work_dir"])
    remote_runs, local_runs = f"{work}/runs", main_clone(REPO) / config["local_runs"]
    rules = fetch.Rules.from_config(config)
    t0 = time.time()
    listing = fetch.list_server(server, remote_runs)
    plan = fetch.make_plan(listing, local_runs, rules)
    print(fetch.describe(plan, len(listing)), flush=True)
    print(f"  (listed in {time.time() - t0:.0f} s; into {local_runs})")
    if args.dry_run or not plan.to_fetch:
        return 0
    if plan.total_bytes > config["max_total_gb"] * fetch.GB and not args.allow_large:
        print(f"refusing: {plan.total_bytes / fetch.GB:.2f} GB is above max_total_gb={config['max_total_gb']}; "
              "ask the project lead, then run with --allow-large", file=sys.stderr)
        return 2
    t1 = time.time()
    code = fetch.transfer(server, remote_runs, local_runs, plan)
    print(f"fetched {len(plan.to_fetch)} files, {plan.total_bytes / fetch.MB:.2f} MB in {time.time() - t1:.0f} s "
          f"(rsync exit {code})")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
