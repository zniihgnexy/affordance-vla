"""One read-only check: are the Mac clone, GitHub and the server on the same `main`; what is uncommitted on the Mac
and the server; which agent/* branches are not merged yet. Nothing is fetched, pulled or written.
    bash scripts/local/sync_status.sh [--json]        (exit 0 when the three mains are the same, 1 otherwise)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from affordance_vla.localsync import main_clone, status  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--server", default=os.environ.get("SIM_SERVER", "estar"))
    ap.add_argument("--server-path", default=os.environ.get("REPO_REMOTE", "affordance-vla"),
                    help="the server's working copy")
    args = ap.parse_args()
    report = status.collect(main_clone(REPO), args.server, args.server_path)
    print(status.as_json(report) if args.json else status.render(report))
    return 0 if report.same_main else 1


if __name__ == "__main__":
    raise SystemExit(main())
