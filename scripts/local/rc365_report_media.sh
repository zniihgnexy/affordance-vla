#!/usr/bin/env bash
# Everything the Mac RoboCasa365 appendix notebook shows, made by the Mac commands themselves (CPU, no window):
#   - one still per task at the moment of contact, labels drawn            -> <out>/<Task>.jpg
#   - rendered state against the recorded video, same frame (PSNR)          -> <out>/render_<Task>.json
#   - labels computed here against the server's extraction (AFFO-15)        -> <out>/labels_<Task>_<ep>.json
#   - what RoboCasa365 occupies on the Mac (code + assets + extra packages, demonstrations), GB -> <out>/footprint.json
#   bash scripts/local/rc365_report_media.sh [OUT_DIR [WEEKLY_DIR]]     # default report/media/experiments/2026-11-30_mac_robocasa_sim
# Needs the env, the pretrain demonstrations (fetch_rc365_data.sh) and the server's records of the episodes compared
# (runs/rc365_labels/extract_v1/episodes/pretrain_<Task>_<ep>.json, pulled from the server's $W/runs/rc365_labels/).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/envs/local/rc365_env.sh"
OUT="${1:-$REPO/report/media/experiments/2026-11-30_mac_robocasa_sim}"
WEEKLY="${2:-$REPO/report/media/weekly_2026_11_30/mac_sim}"   # two stills for the weekly review section
mkdir -p "$OUT"
RC="bash $REPO/scripts/local/rc365.sh"
TASKS=(CoffeeSetupMug PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceSinkToCounter OpenDrawer OpenCabinet TurnOffStove TurnOnSinkFaucet)
LABEL_TASKS=(CoffeeSetupMug OpenDrawer OpenCabinet TurnOffStove TurnOnSinkFaucet)   # the tasks whose labelling spec equals the server's
for task in "${TASKS[@]}"; do
  echo "== $task"
  $RC shot --task "$task" --episode 0 --out "$OUT/$task.png" 2> >(grep -v WARNING >&2)
  "$RC365_PYTHON" -c "import cv2, sys; im = cv2.imread(sys.argv[1]); cv2.imwrite(sys.argv[2], im, [cv2.IMWRITE_JPEG_QUALITY, 85])" "$OUT/$task.png" "$OUT/$task.jpg"
  rm "$OUT/$task.png"
  $RC check-render --task "$task" --episode 0 --out "$OUT/render_$task.json" 2> >(grep -v WARNING >&2) > /dev/null
done
for task in "${LABEL_TASKS[@]}"; do
  for ep in 0 1 2; do
    $RC check-labels --task "$task" --episode "$ep" --out "$OUT/labels_${task}_$ep.json" 2> >(grep -v WARNING >&2)
  done
done
"$RC365_PYTHON" - "$OUT/footprint.json" <<PY
import json, subprocess, sys
def gb(path): return round(int(subprocess.check_output(["du", "-sk", path]).split()[0]) / 1e6, 2)
home, data = "$RC365_HOME", "$RC365_DATA"
assets = gb(home + "/robocasa365/robocasa/models/assets")
code = gb(home + "/robocasa365") - assets + gb(home + "/robosuite") + gb(home + "/pydeps")
print(json.dumps({"assets": assets, "code_and_packages": round(code, 2), "demonstrations": gb(data)}),
      file=open(sys.argv[1], "w"))
PY
cat "$OUT/footprint.json"
# two stills for the weekly review's section (scripts/report/weekly_2026_11_30_mac_sim.py)
mkdir -p "$WEEKLY"
cp "$OUT/TurnOffStove.jpg" "$OUT/OpenDrawer.jpg" "$WEEKLY/"
