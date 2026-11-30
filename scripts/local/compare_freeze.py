"""Compare two `pip freeze` files: list packages whose version differs and packages only one side has.

    python scripts/local/compare_freeze.py <server freeze> <mac freeze>
Used by envs/local/setup_rc365_assets.sh to document where the Mac's sim env differs from the server's RoboCasa env.
"""
import re
import sys
from pathlib import Path


def read_freeze(path: str) -> dict[str, str]:
    out = {}
    for line in Path(path).read_text().splitlines():
        match = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)$", line.strip())
        if match:
            out[match.group(1).lower().replace("_", "-")] = match.group(2)
    return out


def compare(server: dict[str, str], mac: dict[str, str]) -> dict[str, list]:
    return {
        "same": sorted(k for k in server if mac.get(k) == server[k]),
        "different": sorted((k, server[k], mac[k]) for k in server if k in mac and mac[k] != server[k]),
        "server_only": sorted(k for k in server if k not in mac),
        "mac_only": sorted(k for k in mac if k not in server),
    }


def main(server_path: str, mac_path: str) -> None:
    result = compare(read_freeze(server_path), read_freeze(mac_path))
    print(f"identical versions: {len(result['same'])}")
    for name, srv, mac in result["different"]:
        print(f"differs  {name}: server {srv}, mac {mac}")
    print("server only (CUDA, evdev, ...): " + ", ".join(result["server_only"]))
    print("mac only: " + ", ".join(result["mac_only"]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
