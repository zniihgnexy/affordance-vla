"""Inputs of the added sections 8-11 of the affordance-map report (AFFO-81): a read-only copy of small files from the server's NAS.

    python scripts/report/amap_pull_b.py            # needs `ssh estar`; reads the NAS, writes nothing there

Reads `$W/runs/affordance_map_report/handle_demos_v1/` (the 103 demonstrated handle grasps, `scripts/affordance/handle_demo_grasps.py`) and
`$W/runs/affordance_map_report/rim_v1/` (the rim grasps in the simulator, `scripts/affordance/mug_rim_sim.py`): all attempt records,
the grasp moment and key frames of the attempts the figures use (`amap_rim.pick_figure_attempts`). Writes into
`report/media/affordance_map_report/inputs/` (handle_demos/, rim_sim/) and `report/media/affordance_map_report/rim_frames/` (about 3 MB).
"""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
from pathlib import Path

import amap_data as D

NAS = "/mnt/nas/xinyizheng/affordance_vla/runs/affordance_map_report"
HANDLE_DEMOS, RIM_SIM, RIM_FRAMES = D.INPUTS / "handle_demos", D.INPUTS / "rim_sim", D.MEDIA / "rim_frames"


def _ssh(cmd: str) -> bytes:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "estar", cmd], check=True, capture_output=True).stdout


def _tar(root: str, files: list[str], dest: Path) -> None:
    data = _ssh(f"cd {root} && tar cf - {' '.join(files)}")
    dest.mkdir(parents=True, exist_ok=True)
    tarfile.open(fileobj=io.BytesIO(data)).extractall(dest, filter="data")


def pull_handle_demos() -> None:
    _tar(f"{NAS}/handle_demos_v1", ["grasps.json", "mugs.npz"], HANDLE_DEMOS)


def pull_rim_sim() -> list[str]:
    """All attempt records (one JSON list) and config; then the moments and key frames of the attempts the figures use."""
    import amap_rim as R

    RIM_SIM.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(t) for t in _ssh(f"cd {NAS}/rim_v1/attempts && for f in *.json; do tr -d '\\n' < $f; echo; done").decode().splitlines() if t]
    rows.sort(key=lambda r: r["id"])
    (RIM_SIM / "attempts.json").write_text(json.dumps(rows, indent=1))
    (RIM_SIM / "config.json").write_bytes(_ssh(f"cat {NAS}/rim_v1/config.json"))
    chosen = R.pick_figure_attempts(rows)
    ids = sorted({r["id"] for r in chosen.values()})
    _tar(f"{NAS}/rim_v1", [f"moments/{i}.npz" for i in ids], RIM_SIM)
    seq = chosen["sequence"]["id"]
    _tar(f"{NAS}/rim_v1", [f"frames/{seq}_{k}_{cam}.jpg" for k in range(5) for cam in ("agentview_left", "eye_in_hand")], RIM_SIM)
    RIM_FRAMES.mkdir(parents=True, exist_ok=True)
    for p in (RIM_SIM / "frames").glob("*.jpg"):
        p.replace(RIM_FRAMES / p.name)
    return ids


def main() -> None:
    pull_handle_demos()
    print("handle demos:", sorted(p.name for p in HANDLE_DEMOS.iterdir()))
    if "--no-rim" not in __import__("sys").argv:
        print("rim moments:", pull_rim_sim())


if __name__ == "__main__":
    main()
