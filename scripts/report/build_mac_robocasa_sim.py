"""Build report/experiments/2026-11-30_mac_robocasa_sim.ipynb: RoboCasa365 on the Mac (AFFO-24; cells only, execute it).

Usage on the Mac, repository root, after `bash scripts/local/rc365_report_media.sh` (it writes the media):
    python scripts/report/build_mac_robocasa_sim.py report/experiments/2026-11-30_mac_robocasa_sim.ipynb
    python -m jupyter nbconvert --to notebook --execute --inplace report/experiments/2026-11-30_mac_robocasa_sim.ipynb
Tables are copied from the json the Mac commands wrote (media folder) when the cells are built; the notebook computes
nothing. Pictures are shown from report/media/experiments/2026-11-30_mac_robocasa_sim/ by path. In English.
"""

import os
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_robocasa_sim_data as data  # noqa: E402

OUT = Path(sys.argv[1])
REPO = Path(__file__).resolve().parents[2]
MEDIA = REPO / "report/media/experiments/2026-11-30_mac_robocasa_sim"
CACHE = Path(os.environ.get("RC365_MAIN", REPO)) / "runs/rc365_demo/labels"
FREEZE = Path(os.environ.get("RC365_HOME", REPO / "third_party/rc365")) / "freeze_vs_server.txt"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

md("""
# RoboCasa365 on the Mac: replay a demonstration, see its interaction labels

**Appendix of the week of 30 Nov 2026** · AFFO-24 (part of AFFO-22) · CPU only, no model runs

**Where this sits in Pipeline v4.** Steps 0 and 1 learn from RoboCasa365 demonstrations *where the gripper touches an
object or part and where it moves next* (the interaction labels). Until now RoboCasa could only be watched on the server.
This appendix puts the simulator on the Mac: a recorded demonstration is replayed state by state in a MuJoCo window and the
label of its contact is drawn into the scene, so the thing the later steps predict can be looked at.

**What the pictures are.** Each demonstration is a human demonstration: every frame is a simulator state the operator
produced. The drawn labels are **ORACLE**: computed from the replayed contacts and from the joint of the touched part
(code of the server extraction, AFFO-15 / AFFO-18), *not* a model's prediction. Nothing here says a policy can predict them.

- orange dot = contact point · blue line = closing line of the fingers · orange arrow = approach direction
- green arrow = where the part moves next (read from the joint it drives) · purple line = a knob's turn axis, with an arrowhead on the sign
- left of each picture: free camera at the contact; right: the robot's left camera (as in the recorded videos)
""")
code("""
from pathlib import Path

from IPython.display import Image, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "affordance_vla").is_dir())
MEDIA = ROOT / "report/media/experiments/2026-11-30_mac_robocasa_sim"
""")

md("## 1 · The eight tasks, at the moment of contact (Mac renders)\n\nEach command opens the MuJoCo window and replays the whole demonstration at 20 Hz with the labels, "
   "explaining the stages in the terminal; `--set viewer.realtime=0.5` is half speed. Close the window to end.")
for task in data.TASKS:
    info = data.task_notes(CACHE, task)
    notes = "\n".join(f"- *{stage}*: {text}" for stage, text in info["notes"].items())
    md(f"""
### {task}

Instruction: "{info['lang']}" · pretrain split, episode 0 · {info['steps']} recorded states, contact at step {info['step']}

{notes}
""")
    code(f'display(Image(filename=MEDIA / "{task}.jpg"))')
    md(f"```bash\nbash scripts/local/rc365.sh demo --task {task} --episode 0 --labels      # MuJoCo window\n"
       f"bash scripts/local/rc365.sh shot --task {task} --episode 0 --out still.png      # the picture above, no window\n```")

md("## 2 · Does the Mac reproduce what was recorded?\n\n### Rendered state against the recorded video (same frame)\n\n"
   "The simulator state of the demonstration is set and rendered at 256×256; the recorded video frame is the reference "
   "(h264, so some difference is expected). AFFO-10 measured **34–36 dB** for the same comparison on the server "
   "(software rendering).\n\n" + data.psnr_table(MEDIA) + "\n\n```bash\nbash scripts/local/rc365.sh check-render --task TurnOffStove --episode 0\n```")
md("### Labels computed here against the server's extraction (AFFO-15)\n\nThe same `process()` that wrote "
   "`runs/rc365_labels/extract_v1` on the server is run on the Mac for the same episodes; every number of the record is "
   "compared (tolerance 1e-6 m or unit; the contact points are listed on their own, they depend on the MuJoCo version).\n\n" + data.label_table(MEDIA)
   + "\n\n```bash\nbash scripts/local/rc365.sh check-labels --task TurnOffStove --episode 0\n```")

md("## 3 · What was installed on the Mac\n\n" + data.footprint_table(MEDIA) + "\n\n"
   "robocasa `7bfc60c` and robosuite `5ce6643` are the commits the server uses. **The simulator environment is not the "
   "server's:** the Mac runs RoboCasa inside `affordance-vla-sim` (Python 3.10, MuJoCo 3.2.3, numpy 1.24.4: the LIBERO "
   "simulator's), with the pinned robosuite 1.5.2 / RoboCasa 1.0.1 sources in front of it on `PYTHONPATH` for the `rc365.sh` "
   "commands only. Two checks inside RoboCasa's import (MuJoCo 3.3.1, numpy 2.2.5) are worked around "
   "(`affordance_vla/sim/rc365_compat.py`). Versions against the server's freeze (`envs/server/robocasa365_env_freeze.txt`):\n\n"
   "```text\n" + data.freeze_summary(FREEZE) + "\n```\n\n"
   "```bash\nbash envs/local/setup_rc365_assets.sh      # code + assets (~11 GB download) + 3 small packages; no new conda env; safe to re-run\n"
   "bash scripts/local/fetch_rc365_data.sh         # the 8 tasks' demonstrations straight from the official links\n"
   "bash scripts/local/rc365.sh list-demos\n```")

md("""
## 4 · What this shows, and what it does not

- **Shows:** the RoboCasa365 simulator runs on the Mac; a recorded demonstration replays state by state; the interaction
  label of its contact (where, along which line, from where, and where the part moves next) is computed from the replay and
  can be looked at; the Mac and the server agree on every label field to 1e-6, except the contact points (the mean of
  MuJoCo's contact positions), which differ by up to 1.5 mm because the Mac has MuJoCo 3.2.3 and the server 3.3.1; the Mac's
  renders match the recorded video as the table says (34–38 dB, as on the server).
- **Does not show:** anything about a policy. The labels are ORACLE (simulator truth). No model runs on the Mac.
- **Not drawn:** the category-level map of the mug (the pooled grasps of many mugs carried to this mug). The picture shows
  this episode's own grasp; the category map needs the extraction of all instances (server, `runs/rc365_labels/extract_v1`).
- **Next (AFFO-25):** replay policy rollouts from the states saved at evaluation, and pull the server's small results to the Mac.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print("wrote", OUT)
