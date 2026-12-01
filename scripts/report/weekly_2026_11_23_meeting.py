"""Section 0b of the review of the London week 23-29 Nov 2026, added on 30 Nov for the group meeting: the base policy's
recorded episodes as one video, and what runs in a MuJoCo window on the Mac today.

Media: report/media/weekly_2026_11_23/videos/ (made on the server by scripts/report/make_policy_grid_video.py).
"""


def meeting_cells(md, code) -> None:
    md(r"""
## 0b. Watch first: the base policy in the simulator, and what runs on the Mac (added 30 Nov)

**Pipeline position:** step 1, the base policy every later step is compared against (QwenOFT + LoRA, 48 000 steps, AFFO-16;
section 4d). These are **real policy episodes** recorded during the server evaluation, no ORACLE input. Per task one success
(green) and one failure (red), all eight RoboCasa365 tasks; TurnOffStove had no success among its 9 recorded episodes, so it
shows two failures, PickPlaceSinkToCounter had no failure, so two successes. Played at **2× speed**; the time in the label is the
episode's real length (20 Hz control). A/B/C = seen objects / unseen objects / target kitchens.
""")
    code("""
from IPython.display import Video

VID = ROOT / "report/media/weekly_2026_11_23/videos"
Video(str(VID / "base_policy_grid.mp4"), embed=True, width=900)
""")
    md(r"""
If the video stays blank in your viewer, the still below is the same grid at 12 s, and the file
`report/media/weekly_2026_11_23/videos/base_policy_grid.mp4` plays in QuickTime.
""")
    code("""
display(Image(filename=VID / "base_policy_grid_still.jpg", width=700))
""")
    md(r"""
**What to look at.** Pick-and-place mostly works (PickPlaceSinkToCounter 90 / 75 / 80 % in A / B / C). The fixture tasks are
where it fails: TurnOffStove 0 / 5 / 10 %. AFFO-19 (section 4e): **the arm does not stop short, it stops at the part** — in the
stove failures the gripper gets within 8 cm of the knob in 17 of 20 episodes, 7 touch it and the knob does not turn.
**What it means for the pipeline:** what is missing is what the step-1 interaction label carries — where to touch and which way
the part moves (turn axis and sign, pull direction). AFFO-20, running now, tests whether the action follows such a plan when it
is given: R0 = no plan, same extra training (control); R1 / R2 = plan as an embedding, without / with counterfactual samples;
R3 = plan drawn on the image. R0 was at 6 000 of 12 000 steps on 30 Nov 15:30 UTC.

Remake the video (server, needs ffmpeg; about 1 min):

```bash
python scripts/report/make_policy_grid_video.py --eval-dir $W/runs/robocasa365_eval/affo16_eval_base_48000 --out /tmp/base_policy_grid.mp4
```

### Run it on the Mac: simulation preparation

Mac repository root (the main clone, where `runs/` and `data/` live). No model runs on the Mac; windows replay saved simulator
states or recorded demonstrations.

| What | Status on 30 Nov | Where it is set up |
|---|---|---|
| LIBERO: scene, affordance map, replay of our plan-following rollouts | **works now** (env `affordance-vla-sim`) | `scripts/local/sim.sh` |
| RoboCasa365 demonstrations with their interaction labels, in a MuJoCo window | **being set up** (AFFO-24): env `affordance-vla-rc365` installed, assets (24 GB) and the eight tasks' demonstrations (0.8 GB) on the Mac, labels being computed; the commands land on `main` when AFFO-24 is accepted | `scripts/local/rc365.sh` (after AFFO-24) |
| RoboCasa365 policy episodes in a MuJoCo window | **after AFFO-20 + AFFO-25**: AFFO-20 saves the simulator states of its evaluation, AFFO-25 replays them on the Mac; until then, the video above | — |
| Full RoboCasa365 dataset on the server (501 GB, 410 bundles) | downloading since 30 Nov 12:29 UTC, about 76 of 383 bundles by 15:30 | `scripts/data/fetch_robocasa365.sh --all` |

Works now (LIBERO, a window opens; close it to return):

```bash
bash scripts/local/sim.sh list   runs/libero_pro/predicted_g1_hold_s10                                  # rollouts on this Mac, success / steps
bash scripts/local/sim.sh replay runs/libero_pro/predicted_g1_hold_s10/libero_object_swap/task0_ep1.npz  # a success
bash scripts/local/sim.sh replay runs/libero_pro/predicted_g1_hold_s10/libero_object_swap/task0_ep0.npz  # a failure
bash scripts/local/sim.sh map    --suite libero_10 --task 4                                               # affordance map in the scene
bash scripts/local/sim.sh scene  --suite libero_object_swap --task 2 --episode 0                          # the scene alone
```

After AFFO-24 is accepted (RoboCasa365, labels drawn into the scene: orange = contact, green = where the part moves next,
purple = a knob's turn axis and sign; the labels are ORACLE, from the replayed contacts):

```bash
bash scripts/local/rc365.sh list-demos
bash scripts/local/rc365.sh demo --task TurnOffStove --episode 0 --labels     # a knob: the motion the base policy misses
bash scripts/local/rc365.sh demo --task OpenDrawer   --episode 0 --labels     # a handle: closing line + pull direction
```
""")
