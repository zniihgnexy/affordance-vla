"""Section of the review of the London week 30 Nov - 6 Dec 2026: RoboCasa365 on the Mac (AFFO-24).

Imported by the weekly builder, which owns the notebook (AFFO-22). Media: report/media/weekly_2026_11_30/mac_sim/.
Appendix: report/experiments/2026-11-30_mac_robocasa_sim.ipynb (built by scripts/report/build_mac_robocasa_sim.py).
"""


def mac_sim_cells(md, code) -> None:
    md(r"""
## RoboCasa365 on the Mac: the demonstration and its interaction label, in a MuJoCo window

**Pipeline position:** steps 0–1 learn *where to touch and where the part moves next* from RoboCasa365 demonstrations.
Until now this could only be watched on the server; now a recorded demonstration replays on the Mac and the label is drawn
into the scene. **The drawn labels are ORACLE** (computed from the replayed contacts and the touched part's joint), not model
predictions; no model runs on the Mac.

Orange dot = contact · blue line = closing line · orange arrow = approach · green arrow = where the part moves next · purple =
a knob's turn axis and sign.
""")
    code("""
from IPython.display import Image, display

MAC = ROOT / "report/media/weekly_2026_11_30/mac_sim"
display(Image(filename=MAC / "TurnOffStove.jpg"))
display(Image(filename=MAC / "OpenDrawer.jpg"))
""")
    md(r"""
Three commands worth running (Mac, repository root, after `bash envs/local/setup_rc365_assets.sh` and `bash scripts/local/fetch_rc365_data.sh`):

```bash
bash scripts/local/rc365.sh demo --task TurnOffStove --episode 0 --labels   # a knob: turn axis + sign
bash scripts/local/rc365.sh demo --task OpenDrawer   --episode 0 --labels   # a handle: closing line + pull direction
bash scripts/local/rc365.sh demo --task CoffeeSetupMug --episode 0 --labels # an object grasp
```

All eight tasks, the render-against-video table (PSNR) and the label comparison with the server are in the appendix
[`report/experiments/2026-11-30_mac_robocasa_sim.ipynb`](experiments/2026-11-30_mac_robocasa_sim.ipynb).
""")
