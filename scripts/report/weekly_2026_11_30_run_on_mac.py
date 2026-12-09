"""Section 8 of the review of 30 Nov - 6 Dec 2026: every Mac command of the week, as it ran on the Mac (offscreen, CPU, no window).

The results are those written by scripts/report/run_mac_commands_2026_11_30.py into
report/media/weekly_2026_11_30/run_on_mac/results.json (command, exit code, seconds, last lines of output); the cell below only
shows that file. Window versions are listed for a person and were not run by the agent.
"""

RESULTS = "report/media/weekly_2026_11_30/run_on_mac/results.json"
MEDIA = "report/media/weekly_2026_11_30/run_on_mac"
# output lines that say nothing about the result (library warnings, a path): dropped by the runner and by the table below
NOISE = ("robosuite WARNING", "mimicgen environments not imported", "Gym has been unmaintained", "Please upgrade to Gymnasium",
         "See the migration guide", "[done]")

TABLE_CELL = f'''
import json

from IPython.display import Markdown

results = json.loads((ROOT / "{RESULTS}").read_text())
rows = ["| # | Section | Command (repository root) | Exit | Seconds | Result (last output line) |", "|---|---|---|---|---|---|"]
for cid, r in sorted(results.items(), key=lambda kv: int(kv[0][1:])):
    kept = [ln for ln in r["tail"] if not any(n in ln for n in {NOISE!r})]
    last = (kept[-1] if kept else "").replace("|", "/")[:150]
    rows.append(f"| {{cid}} | {{r['section']}} | `{{r['command']}}` | {{r['exit_code']}} | {{r['seconds']}} | {{last}} |")
display(Markdown("\\n".join(rows)))
print("ran:", min(r["ran_at"] for r in results.values()), "to", max(r["ran_at"] for r in results.values()))
'''.strip("\n")


def run_on_mac_cells(md, code) -> None:
    md(r"""
## 8 · Run it on the Mac

All commands of the week in one place. They were run on the Mac on 6 Dec 2026 (m1-m10, m14) and 9 Dec 2026 (m11-m13, m15-m20, once the server was reachable again) by the script
`scripts/report/run_mac_commands_2026_11_30.py` (offscreen frames, CPU, plain `python`, no window, one simulator process at a time); the table is
what that script recorded. Prerequisites once: `bash envs/local/setup_sim_env.sh`, `bash envs/local/setup_rc365_assets.sh`,
`bash scripts/local/fetch_rc365_data.sh`. From the repository root:

```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH
python scripts/report/run_mac_commands_2026_11_30.py            # all of them, ~10 min; --only m3 m7 for some
```
""")
    code(TABLE_CELL)
    md(r"""
*Two things about m11-m20.* **m12** is a dry run: `fetch_results.sh` would pull 1.83 GB (43,040 files), above its own 1 GB limit, so the full fetch was not run (it needs the project
lead's word). **m13** pulled only AFFO-20's ten evaluation runs with `rsync` (no videos): a deviation from "use `fetch_results.sh`", and 185 MB on disk. m16-m19 play
the real recorded rollouts (section 2); m20 is the base-frame check (section 2). All ran offscreen on CPU.
""")
    md(r"""
*A still from m2 (demonstration, label drawn: contact, closing line, approach, the knob's turn axis) and the clip from m7 (a FAKE rollout: the
demonstration's own states, marked fake, with its label as the plan; it tests the viewer, not a policy):*
""")
    code(f'display(Image(filename=ROOT / "{MEDIA}/shot_TurnOffStove_0.png", width=640))')
    code(f'display(Video(ROOT / "{MEDIA}/rollout_fake.mp4", width=640))')
    md(r"""
**Window versions, for a person to run** (an agent opens no MuJoCo window; same simulator, same data):

```bash
bash scripts/local/rc365.sh demo --task TurnOffStove --episode 0 --labels                  # replay a demonstration, labels drawn
bash scripts/local/rc365.sh demo --task OpenDrawer   --episode 0 --labels
bash scripts/local/rc365.sh rollout runs/robocasa365_eval/affo20_R2_plan_A --task OpenDrawer --episode 0 --given moved   # a real rollout (after fetch_results.sh)
bash scripts/local/sim.sh grasp --suite libero_object_swap --task 2                        # the closed-loop grasp on the desk, live
```
""")
