"""Section of the review of the London week 30 Nov - 6 Dec 2026: RoboCasa365 on the Mac (AFFO-24; rollouts AFFO-25).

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
    md(r"""
### Policy rollouts on the Mac: the plan a rollout was given, drawn into the scene (AFFO-25)

**Pipeline position:** step 1 test "does the action obey the plan?" (AFFO-20) records, for the first episodes of every evaluation cell, the
simulator state of every step, the actions and the plan given at every policy query. The Mac plays them back state by state and draws the plan
into the scene, so a rollout can be watched here without a model (**real:** the recorded states of the evaluation; **ORACLE:** the plan, which is
the ground-truth contact, or the same contact moved 10 cm).

**These pictures are FAKE rollouts**: no real evaluation had stored states yet, so `record-fake` wrote the demonstration's states and actions in
the evaluation's layout (marked `fake`), with the demonstration's own label as the plan. They test the viewer, not a policy.
Green dot = the plan's true contact, red dot = the moved plan the policy is given, grey = the offset, orange arrow = approach, blue = closing line,
green arrow = where the part moves, purple = a knob's turn axis. Left: the robot's wide camera; right: close-up of the plan's contact.
""")
    code("""
from IPython.display import Image, Video, display

MAC = ROOT / "report/media/weekly_2026_11_30/mac_sim"
display(Image(filename=MAC / "rollout_fake_OpenDrawer_moved.jpg", width=520))
display(Image(filename=MAC / "rollout_fake_TurnOffStove_true.jpg", width=520))
Video(str(MAC / "rollout_fake_OpenDrawer_moved.mp4"), embed=True, width=640)
""")
    md(r"""
```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH
bash scripts/local/fetch_results.sh                                       # the server's small results, incl. the recorded states, into runs/
bash scripts/local/rc365.sh list runs/robocasa365_eval/<run>              # which rollouts can be played
bash scripts/local/rc365.sh rollout runs/robocasa365_eval/<run> --task OpenDrawer --episode 0 --given moved   # MuJoCo window (for a person)
bash scripts/local/rc365.sh rollout runs/robocasa365_eval/<run> --task OpenDrawer --episode 0 --given moved --out clip.mp4   # no window
bash scripts/local/rc365.sh record-fake --task OpenDrawer --episode 0     # a FAKE rollout to try it before a real one exists
bash scripts/local/sync_status.sh                                         # Mac clone, GitHub, server on the same main?
```
""")
