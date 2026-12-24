# Experiment index

Every command runs from the repository root. GPU work goes through the shared queue of the A6000 server
(`scripts/server/submit_queue_job.sh`), never directly. `$W` is the NAS work dir
`/mnt/nas/xinyizheng/affordance_vla`, which holds data, models and every run folder (`runs/` in the server
checkout links to `$W/runs`); none of it is in git. Results and their reading are in the records under
`docs/vla/` and the notebooks under `report/`.

Settings of the GPU jobs are environment variables of their wrapper (documented at the top of each
wrapper); the exact arguments every training run used are stored in its `metrics.json` (`args`). Moving
these settings into `configs/` is still open (AGENTS.md, Part B).

## 0. Local simulator (Mac, CPU; no model runs)

```bash
bash envs/local/setup_sim_env.sh            # conda env affordance-vla-sim (MuJoCo 3.2.3, robosuite 1.4.0, ...)
bash scripts/local/fetch_sim_data.sh        # LIBERO-PRO at eafdb80 + task files + image-free evaluation logs + L maps
bash scripts/local/sim.sh scene  --suite libero_object_swap --task 2 --episode 0     # open a task's scene
bash scripts/local/sim.sh map    --suite libero_10 --task 4                          # L's 3D interaction maps on the objects
bash scripts/local/sim.sh grasp  --suite libero_object_swap --task 2 --object ketchup_1  # scripted pick-and-place
bash scripts/local/sim.sh list   runs/libero_pro/predicted_g1_hold_s10              # logged test episodes
bash scripts/local/sim.sh replay runs/libero_pro/predicted_g1_hold_s10/libero_object_swap/task2_ep0.npz
```

Defaults: `configs/sim/local.yaml`; override with `--config FILE` or `--set key=value`. Everything is shown
live in the MuJoCo viewer. `replay` reruns a server test episode with the actions the policy returned there;
checked on three logs (success and failure, with and without plans): same outcome and step count, end
effector within 0.5 mm of the server's log; on 23 Nov also on LIBERO-10 (same outcomes, within 6 mm). The
terminal narration is in English. Demo commands for the week-2 meeting: section 6 of
`report/2026-11-16_weekly_review.ipynb`. Walk-through of a test, in Chinese: `docs/local_simulation.md`.

## 1. Data (server, CPU)

| Step | Command | Output |
| --- | --- | --- |
| LIBERO demonstrations (states and actions only, by byte ranges) | `source envs/server/libero_env.sh && $LIBERO_PYTHON scripts/data/fetch_libero_states.py libero_object $W/data/libero_states/libero_object` | `$W/data/libero_states/<suite>/` |
| Replay them in the simulator, one log per demonstration | `SUITE=libero_object bash scripts/data/replay_libero_states.sh` | `$W/runs/plan_following/demos/` |
| Plan dataset (tracks, images, contact offsets) | `python scripts/data/build_plan_dataset.py --logs $W/runs/plan_following/demos --out $W/runs/plan_following/dataset10` | `dataset10/` (LIBERO-Object, 10 tasks) |
| LIBERO-Spatial | `SUITE=libero_spatial RAW=$W/data/libero_states/libero_spatial OUT=$W/runs/plan_following/demos_spatial bash scripts/data/replay_libero_states.sh`, then `build_plan_dataset.py ... --container plate_1 --bddl-dir $W/repos/LIBERO-PRO/libero/libero/bddl_files/libero_spatial` | `dataset_spatial/` |
| Replay with object orientations (Pipeline v3, L) | `OUT=$W/runs/plan_following/demos_pose bash scripts/data/replay_libero_states.sh`; LIBERO-10: `SUITE=libero_10 RAW=$W/data/libero_states/libero_10 OUT=$W/runs/plan_following/demos_libero10 MAX_JOBS=30 bash scripts/data/replay_libero_states.sh` | `demos_pose/` (500), `demos_libero10/` (500) |
| 3D canonical interaction maps (Pipeline v3, L2) | `source envs/server/libero_env.sh && PYTHONPATH=.:$PYTHONPATH $LIBERO_PYTHON scripts/data/build_interaction_labels.py --suite libero_object --demos $W/runs/plan_following/demos_pose --out $W/runs/interaction_labels/object`; LIBERO-10: `--suite libero_10 --demos .../demos_libero10 --out .../interaction_labels/libero10` | `maps.npz`, `summary.json`, `check/<category>.png` |
| LIBERO-90 mug demonstrations (Pipeline v4 step 0 (1)): states and actions of the 10 tasks that hold a mug, replayed with object poses | `source envs/server/libero_env.sh && $LIBERO_PYTHON scripts/data/fetch_libero_states.py libero_90 $W/data/libero_states/libero_90 --only <the 10 task names>`, then `SUITE=libero_90 RAW=$W/data/libero_states/libero_90 OUT=$W/runs/plan_following/demos_libero90_mug MAX_JOBS=30 bash scripts/data/replay_libero_states.sh` | `libero_90/`, `demos_libero90_mug/` (500 logs) |
| Mug transfer check (Pipeline v4 step 0 (1)): leave one mug mesh out, carry the map of the other two to it by nearest point and by NDF | `bash scripts/data/run_mug_transfer_check.sh collect`; `bash scripts/server/submit_queue_job.sh 164 mug_ndf 8000 3 "cards=<free cards>" -- bash $PWD/scripts/data/run_mug_transfer_check.sh ndf` (GPU, about 1 h at most; needs `$W/repos/ndf_robot` and `$W/models/ndf/multi_category_weights.pth`); `bash scripts/data/run_mug_transfer_check.sh evaluate`. Settings: `configs/mug_transfer/mug_mesh.yaml`; record: `docs/vla/2026-11-25_VLA_branch_第0步_mug搬运检查.md` | `$W/runs/mug_transfer/mug_mesh/` (`results.md`, `results.json`, `figures/`) |
| HOT3D demo: what can a human-hand dataset give our map (AFFO-11; CPU; hot3d env) | `bash envs/server/setup_hot3d_env.sh` once, then `bash scripts/data/fetch_hot3d_demo.sh` (2 clips + 3 meshes, 0.6 GB, no sign-up), then `source envs/server/hot3d_env.sh && PYTHONPATH=. python scripts/data/hot3d_contact_demo.py --out $W/runs/hot3d_demo/mug_white_v2` (30 s; `--threshold-mm 5`, `--hand-points 4000`, `--max-drift-deg 20` are the defaults; `--hand-points 0` uses the hand mesh vertices, `--max-drift-deg 180` does not split a hold) | `overlay.png`, `contact.png`, `maps.npz` (one map in `interaction_labels.load_maps` format), `summary.json`; copies in `report/media/weekly_2026_11_23/hot3d/`; record `docs/vla/2026-11-25_VLA_branch_HOT3D评估.md` |
| Logs for the local simulator | `python scripts/data/export_sim_logs.py --root $W/runs/libero_pro --out $W/cache/sim_logs/libero_pro --runs released ...` | image-free copies |

`dataset` (6 tasks) and `dataset_salad` (1 task) are earlier subsets of LIBERO-Object built the same way.

## 2. Action head trained to follow plans (GPU)

Wrapper `scripts/vla/run_plan_following_gpu.sh` (stages `train`, `eval`) around `scripts/vla/train_plan_following.py`:

```bash
bash scripts/server/submit_queue_job.sh 160 plan_s10 26000 3 "cards=5" -- \
  env RUN=s10_scale_own10 DATA=$W/runs/plan_following/dataset10 COUNTERFACTUAL=shift+other+release \
      SUPERVISION=actions STEPS=4000 STAGES=train \
      TRAIN_ARGS="--rigid-tail 0.18 --scale-from-start --own-approach" \
      bash ~/affordance-vla/scripts/vla/run_plan_following_gpu.sh
```

Shared by all runs: released starVLA QwenPI checkpoint (`Qwen3-VL-PI-LIBERO-4in1`, steps 100000) on
`Qwen3-VL-4B-Instruct`, frozen VLM, LoRA rank 16, lr 2e-4, 8 frames x 2 noise draws per step, path weight
0.2, shift radius 0.18 m, 5 held-out demonstrations per instruction, seed 7. The table is generated from each
run's `metrics.json`; `TRAIN_ARGS` lists the options that differ from today's defaults.

| Run (`RUN`) | `DATA` | `COUNTERFACTUAL` | `SUPERVISION` | `STEPS` | `TRAIN_ARGS` |
| --- | --- | --- | --- | --- | --- |
| `s1_none` | `dataset_salad` | none | path | 1200 | `-` |
| `s1_shift` | `dataset_salad` | shift | path | 1200 | `-` |
| `s1_actions` | `dataset_salad` | shift | actions | 1200 | `-` |
| `s2_none` | `dataset` | none | path | 2400 | `-` |
| `s2_other` | `dataset` | shift+other | path | 2400 | `-` |
| `s2_actions` | `dataset` | shift+other | actions | 2400 | `-` |
| `s2b_actions` | `dataset` | shift+other | actions | 2400 | `-` |
| `s3_noise` | `dataset` | none | path | 2400 | `--contact-noise 0.05 --plan-dropout 0.15` |
| `s4_actions10` | `dataset10` | shift+other | actions | 4000 | `-` |
| `s5_deep` | `dataset` | none | path | 2400 | `--contact-noise 0.05 --plan-dropout 0.15 --deep-plan` |
| `s6_release` | `dataset` | shift+other+release | actions | 2400 | `-` |
| `s7_align` | `dataset` | shift+other | actions | 2400 | `--rigid-tail 0.18 --align-first` |
| `s8_align_release` | `dataset` | shift+other+release | actions | 2400 | `--rigid-tail 0.18 --align-first` |
| `s9_align_release10` | `dataset10` | shift+other+release | actions | 4000 | `--rigid-tail 0.18 --align-first` |
| `s10_scale_own10` | `dataset10` | shift+other+release | actions | 4000 | `--rigid-tail 0.18 --scale-from-start --own-approach` |
| `s11_scale_own_noise10` | `dataset10` | shift+other+release | actions | 4000 | `--other-noise 0.02 --rigid-tail 0.18 --scale-from-start --own-approach` |

The default labels for new action heads are those of `s10` (decision of 2026-11-16). Label rules changed in
code between runs with the same arguments (`s2_actions` and `s2b_actions` differ only in the label fix of
11-13), so runs before 2026-11-16 are reproduced exactly only with the code of their date (git history and
the records in `docs/vla/`).

## 3. Plan head (GPU)

Wrapper `scripts/vla/run_plan_predictor_gpu.sh` around `scripts/vla/train_plan_predictor.py` (data `dataset10`,
lr 3e-4, hidden 512, seed 7, tested on the first frames of the `released` LIBERO-PRO run):

| Run | Head | Steps | Command settings |
| --- | --- | --- | --- |
| `p1` | regress (contact coordinates) | 3000 | `RUN=p1` |
| `g1` | grid (scores the 8 x 8 image cells) | 2500 | `RUN=g1 HEAD=grid STEPS=2500` |

**E1 of Pipeline v3 (semantic probe, no training):** for the first frame of every LIBERO-PRO rollout that kept its
images, instruction-to-cell similarity maps of the frozen VLM on every layer, and the head `g1` scored the same way.

```bash
bash scripts/server/submit_queue_job.sh 164 semantic_probe_e1_fix2 22000 6 -- \
    env RUN=e1 bash ~/affordance-vla/scripts/vla/run_semantic_probe_gpu.sh
```

Output `$W/runs/semantic_probe/e1/{probe.npz,summary.json}`. Defaults: `RUNS="released spatial_released_seed7"`,
`PREDICTOR=g1`, offsets from `dataset10` (frames whose target has no grasp offset there are scored without the 3D
error).

## 4. LIBERO-PRO evaluation (GPU policy server + CPU simulators)

Wrapper `scripts/eval/run_libero_pro_gpu.sh` (simulator side: `scripts/eval/rollout_libero_logged.py`, whose
episode loop is `affordance_vla/sim/episode.py`). Default suites: `libero_object_swap` (position perturbation)
and `libero_object_task` (task perturbation), 10 tasks, `TRIALS=20` starts per task, `SEED=7`.

| Run folder (`NAME`) | Settings |
| --- | --- |
| `released` | (none: the released checkpoint without a plan) |
| `oracle_plan_<head>` | `ADAPTER=<head> PLAN=oracle` |
| `predicted_g1_hold_<head>` | `ADAPTER=<head> PLAN=predicted PREDICTOR=g1 HOLD=1` |
| `full_released_seed<s>`, `full_oracle_s9_seed<s>`, `full_g1_hold_s9_seed<s>` | as above with `TRIALS=50 SEED=<s>`, s = 7, 8, 9 (the papers' protocol) |
| `spatial_released_seed<s>` | `SUITES="libero_spatial_swap libero_spatial_task" TRIALS=50 SEED=<s>` |

```bash
bash scripts/server/submit_queue_job.sh 162 pro_g1_hold_s10 16000 3 "cards=5" -- \
  env NAME=predicted_g1_hold_s10 ADAPTER=s10_scale_own10 PLAN=predicted PREDICTOR=g1 HOLD=1 \
      bash ~/affordance-vla/scripts/eval/run_libero_pro_gpu.sh
```

## 5. Notebooks (server, CPU; read finished runs only)

One weekly review per London calendar week, from `report/`:
`python ../scripts/report/build_weekly_<YYYY_MM_DD>.py <YYYY-MM-DD>_weekly_review.ipynb` (the week's Monday).
Experiment notebooks (appendices of their week), from `report/experiments/`:
`python ../../scripts/report/build_<name>.py <notebook>.ipynb`. Then
`python -m jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb`. Each builder's docstring
names its notebook and inputs; media go to the tracked `report/media/`.
Week 3 (`report/2026-11-23_weekly_review.ipynb`, built by `scripts/report/build_weekly_2026_11_23.py`, one module per section
`scripts/report/weekly_2026_11_23_<topic>.py`) reads only tracked files, so it also builds and executes on the Mac (env with
nbformat and jupyter, e.g. `affordance3d`); its section 7 lists the demo commands of the week.
The layer-level pipeline figures are rendered on the Mac (needs Google Chrome):
`python scripts/report/render_pipeline_detail.py report/media/pipeline_overview/detail/pipeline_v3_layers.html`.

## 6. RoboCasa365 set-up check (Pipeline v4 step 0, AFFO-10; server)

Record: `docs/vla/2026-11-25_VLA_branch_第0步_RoboCasa365搭建.md`. Needs the conda env
`/data/xinyizheng/envs/robocasa365` (simulator, CPU) and `starvla` (training, GPU); data and assets on the NAS.

```bash
bash envs/server/setup_robocasa365_env.sh                 # env, pinned code, assets (22 GB), idempotent
bash scripts/data/fetch_robocasa365.sh [--dry-run] [TASK ...]   # default CoffeeSetupMug OpenDrawer TurnOffStove, 1.4 GB
source envs/server/robocasa365_env.sh                     # $RC365_PYTHON, software rendering
"$RC365_PYTHON" scripts/data/replay_robocasa365.py --task CoffeeSetupMug OpenDrawer TurnOffStove --episodes 5 \
    --out $W/runs/robocasa365_replay/<run>                # re-render from saved states; depth, segmentation, PSNR, timings
"$RC365_PYTHON" scripts/report/make_rc365_figures.py --replay $W/runs/robocasa365_replay/<run> \
    --out report/media/weekly_2026_11_23/robocasa365      # figures of the weekly review
```

Training and evaluation of starVLA on three tasks (configs `configs/rc365/`; wrappers document their settings):

```bash
# QwenOFT (MLP head), frozen VLM; FREEZE= trains everything; CONFIG=...qwenpi_rc365_3tasks.yaml is QwenPI
bash scripts/server/submit_queue_job.sh 164 rc365_oft 30000 1 "cards=6 7" -- \
    env RUN=<run> CONFIG=$PWD/configs/rc365/qwenoft_rc365_3tasks.yaml BATCH=8 STEPS=300 \
    bash $PWD/scripts/rc365/run_train_gpu.sh              # -> $W/runs/robocasa365_starvla/<run>/{train.log,PEAK_MEMORY.txt,checkpoints/}
bash scripts/server/submit_queue_job.sh 164 rc365_eval 20000 1 "cards=6 7" -- \
    env CKPT=$W/runs/robocasa365_starvla/<run>/checkpoints/steps_300_pytorch_model.pt EPISODES=10 \
    bash $PWD/scripts/rc365/run_eval_gpu.sh               # -> $W/runs/robocasa365_eval/eval_<run>/{summary.txt,client_<Task>.log,videos/}
```

| Run | Settings | Result |
| --- | --- | --- |
| `qwenoft_rc365_frozen` | QwenOFT, frozen VLM, batch 8, 300 steps | peak 11.42 GiB, 0.445 s/step model time |
| `qwenpi_rc365_3tasks_frozen` | QwenPI, frozen VLM, batch 8 | out of memory (46.41 GiB) |
| `qwenpi_rc365_frozen_b1` | QwenPI, frozen VLM, batch 1 | out of memory (41.46 GiB) |
| `qwenpi_rc365_full_b1` | QwenPI, all weights, batch 1 | out of memory (37.30 GiB) |
| `qwenoft_rc365_full_b1` | QwenOFT, all weights, batch 1 | out of memory in the first backward (29.64 GiB allocated, 42.22 GiB reserved) |
| `eval_qwenoft_frozen_300` | evaluation of the 300-step QwenOFT, 10 episodes x 3 tasks | 0/30 successes, 4.2 / 5.1 / 5.2 min per episode, 55 min wall |

## 8. RoboCasa365 interaction labels (Pipeline v4 step 1 (1), AFFO-15; server, CPU only)

Record: `docs/vla/2026-11-26_VLA_branch_第1步_交互map标签.md`. Needs the `robocasa365` env (`envs/server/robocasa365_env.sh`);
the charts run in any env with matplotlib (`envs/server/libero_env.sh`). Data and outputs on the NAS (`$W/runs/rc365_labels/`).

```bash
bash scripts/data/fetch_robocasa365.sh --dry-run --split pretrain CoffeeSetupMug ...   # sizes first; --split target|pretrain, human demos only
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
"$RC365_PYTHON" scripts/data/rc365_extract.py --config configs/rc365_labels/extract.yaml       # replay 8 tasks, record grasps / touches (24 procs, ~1 h)
"$RC365_PYTHON" scripts/data/rc365_label_check.py --config configs/rc365_labels/check.yaml --stage all   # counts, mug transfer + treatments, part consistency (~1 min)
"$RC365_PYTHON" scripts/data/rc365_label_figures.py --config configs/rc365_labels/figures.yaml          # labels projected on rendered frames
source envs/server/libero_env.sh; "$LIBERO_PYTHON" scripts/data/rc365_label_charts.py --config configs/rc365_labels/check.yaml \
    --out report/media/weekly_2026_11_23/interaction_labels
```

| Run | Settings | Result |
| --- | --- | --- |
| `extract_v1` | 8 atomic tasks, pretrain + target human demonstrations (part tasks: first 150 target episodes) | 1647 episodes replayed (1717 files incl. an earlier partial run); mug 103 pretrain / 503 target grasps, cup 0 / 4, bowl 1 / 2; record section 3 |
| `check_v1` | pass lines of step 0 (landing >= 0.8, closing-axis median < 20 deg); treatments plain / ring / robot | mug: plain 0.79 / 12.9 deg, ring 0.89 / 12.9 deg (pass), robot 0.33 / 14.8 deg; 4 of 5 held-out mugs pass, mug_8 does not; parts: closing line 0.71-0.94 alike across kitchens, stove knob motion not; record sections 3-4 |

## 9. RoboCasa365 label follow-ups (Pipeline v4 step 1 (3), AFFO-18; server, CPU only)

Record: `docs/vla/2026-11-26_VLA_branch_第1步_旋钮标签与把手对齐.md`. Reads `extract_v1` of section 8 (nothing is replayed except for the part figures); outputs in `$W/runs/rc365_labels/check_v2/`.

```bash
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
"$RC365_PYTHON" scripts/data/rc365_joint_check.py --config configs/rc365_labels/joint_check.yaml     # knob frame diagnosis; joint-derived vs gripper label of 4 part tasks (seconds)
"$RC365_PYTHON" scripts/data/rc365_mug_align.py --config configs/rc365_labels/mug_align.yaml         # mug transfer check, handle aligned (seconds); --set handle_x0=1.1 --set out=... for the sensitivity
"$RC365_PYTHON" scripts/data/rc365_joint_figures.py --config configs/rc365_labels/joint_figures.yaml # labels on rendered frames (~3 min)
source envs/server/libero_env.sh; export PYTHONPATH=$PWD:$PYTHONPATH
"$LIBERO_PYTHON" scripts/data/rc365_joint_charts.py --config configs/rc365_labels/joint_check.yaml --out report/media/weekly_2026_11_23/label_followups
"$LIBERO_PYTHON" scripts/data/rc365_mug_figure.py --config configs/rc365_labels/mug_align.yaml --out report/media/weekly_2026_11_23/label_followups
```

| Run | Settings | Result |
| --- | --- | --- |
| `check_v2/joint_parts.json`, `knob_diagnosis.json` | `joint_check.yaml`: four part tasks, new label = joint axis / anchor and the sign of the joint change (1 s window or whole demonstration) | stove-knob contact scatter 32.9 -> 2.02 cm with the joint anchor as origin (body origin is 49 cm from the knob); drawer / door handle motion consistent across kitchens 0.73 -> 1.00, 0.91 -> 0.98; faucet 0.49 -> 0.91 (67 deg from the gripper direction); knob translation direction 0.15, turn axis + sign 0.85-0.93 per stove design (record sections 2-3) |
| `check_v2/mug_align.json` | `mug_align.yaml`: handle length aligned (`length`) or registered (`registered`) before the nearest-point transfer; plain / ring | `none` rows equal AFFO-15's; `length` + ring: 0.94 / 12.0 deg, `mug_8` 0.84 / 10.9 deg (pass); `registered` + ring: `mug_8` 0.87 / 20.5 deg (axis 0.5 deg over the line) (record section 4) |
| `check_v1_repro/` | `check.yaml --set out=runs/rc365_labels/check_v1_repro` | `counts.json`, `objects.json`, `parts.json` byte-identical to `check_v1/` |

## 10. RoboCasa365 base policy (Pipeline v4 step 1 (2), AFFO-16; server)

Record: `docs/vla/2026-11-26_VLA_branch_第1步_底座策略.md`. QwenOFT with LoRA on the language-model layers, trained with the
MLP action head on the PRETRAIN split of eight atomic tasks (MimicGen + human demonstrations, no target demonstrations),
evaluated on seen and unseen object instances. One card at a time, queue priority 164, cap 40 GPU hours.
Settings: `configs/rc365/qwenoft_lora_rc365_8tasks.yaml` (training), `configs/rc365/base_policy_eval.yaml` (evaluation),
`configs/rc365/data_registry_affo16/data_config.py` (mixtures). Needs the envs of section 6; run from the repo root.

```bash
# data (CPU): MimicGen pretrain, 55.0 GB for the eight tasks (--dry-run prints sizes; --max-gb stops above N GB); human: --source human
bash scripts/rc365/fetch_pretrain_demos.sh --source mg [--dry-run]
MIX=affo16_rc365_pretrain_<Task> bash scripts/rc365/prepare_train_data.sh      # CPU: step index + statistics of one task (or the whole mixture)
# checks (CPU)
bash scripts/rc365/check_train_eval_alignment.sh                              # training data path vs evaluation input, same raw step
source envs/server/robocasa365_env.sh && PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/check_env_conditions.py --task OpenDrawer
# LoRA trial: peak memory and step time at several batch sizes
bash scripts/server/submit_queue_job.sh 164 rc365_lora_trial 40000 1 "cards=0 1 2 3 5 6 7" -- \
    env PREFIX=affo16_lora_trial bash $PWD/scripts/rc365/run_lora_trial_gpu.sh
# training (restartable: the same RUN continues from its latest checkpoint)
bash scripts/server/submit_queue_job.sh 164 rc365_base 40000 1 "cards=0 1 2 3 5 6 7" -- \
    env RUN=affo16_base_oft_lora bash $PWD/scripts/rc365/run_train_base_gpu.sh      # -> $W/runs/robocasa365_starvla/<RUN>/
# evaluation: fold the adapters into the weights (CPU), then server + 24 simulator clients (BENCH=1: measure server capacity first)
python scripts/rc365/merge_lora_checkpoint.py --ckpt $W/runs/robocasa365_starvla/<RUN>/checkpoints/steps_N_pytorch_model.pt \
    --out $W/runs/robocasa365_starvla/<RUN>_merged_N
bash scripts/server/submit_queue_job.sh 164 rc365_eval_base 20000 1 "cards=0 1 2 3 5 6 7" -- \
    env CKPT=$W/runs/robocasa365_starvla/<RUN>_merged_N/checkpoints/steps_N_pytorch_model.pt RUN=<name> \
    OVERRIDES="conditions=[A,B,C]" bash $PWD/scripts/rc365/run_eval_base_gpu.sh     # -> $W/runs/robocasa365_eval/<name>/
python scripts/rc365/summarise_eval.py $W/runs/robocasa365_eval/<name>              # table.md, summary.json
python scripts/rc365/video_montage.py --out sheet.png <videos>                      # look at failures
python scripts/rc365/classify_failures.py $W/runs/robocasa365_eval/<name>           # failures.json: class of every failed episode
/data/xinyizheng/envs/starvla/bin/python scripts/report/make_base_policy_figures.py --eval $W/runs/robocasa365_eval/<name> \
    --train $W/runs/robocasa365_starvla/<RUN> --out report/media/weekly_2026_11_23/base_policy   # success, failure and loss figures
```

Result (2026-11-27): run `affo16_base_oft_lora` (48000 steps, batch 16, seed 42) evaluated as `affo16_eval_base_48000`:
A 74/160, B 74/160, C 82/160; 26.5 of the 40 GPU hours. Details and the open problems: the record file above.

## 11. RoboCasa365 base-policy checks (Pipeline v4 step 1 (4a), AFFO-19; server)

Record: `docs/vla/2026-11-27_VLA_branch_第1步_底座检查.md`. Three checks of the section-10 base policy before any method is
added: success against training steps, why the arm stops at the stove knob and the faucet, and seen against unseen object
instances with more episodes. Cap: 4 GPU hours of the 13.5 left of AFFO-16's 40; one card at a time, queue priority 164.
The checkpoints are the merged ones of section 10 (`scripts/rc365/merge_lora_checkpoint.py`, output folders
`affo16_base_oft_lora_merged_{16000,32000,48000}`). The evaluation code is section 10's; the new parts are all off unless
asked for: `--probes part,objects` (`affordance_vla/sim/rc365_probe.py`), `first_episode` (config key), `CONFIG` (job
variable). Every episode seed is `crc32(base_seed/task/index)`, so the same index is the same kitchen across runs and splits.

```bash
# (1) 16000 / 32000 steps, condition A, 8 tasks x 20 episodes (configs/rc365/base_checks_steps.yaml)         -> affo19_steps<N>_A
bash scripts/server/submit_queue_job.sh 164 rc365_affo19_steps 20000 1 "cards=0 1 2 3 5 6 7" -- \
    env PHASE=steps bash $PWD/scripts/rc365/run_base_checks_gpu.sh
# (2) TurnOffStove, TurnOnSinkFaucet with the part probe, n_act 8 and 4 at the same time (base_checks_stuck.yaml)   -> affo19_stuck_nact{8,4}
bash scripts/server/submit_queue_job.sh 164 rc365_affo19_stuck 25000 1 "cards=0 1 2 3 5 6 7" -- \
    env PHASE=stuck bash $PWD/scripts/rc365/run_base_checks_gpu.sh
# (3) four pick tasks, A and B, episodes 20-79 (base_checks_instances.yaml; EXTRA="episodes=N" cuts the episodes)    -> affo19_instances_AB_20_79
bash scripts/server/submit_queue_job.sh 164 rc365_affo19_instances 20000 1 "cards=0 1 2 3 5 6 7" -- \
    env PHASE=instances bash $PWD/scripts/rc365/run_base_checks_gpu.sh
# objects of the episodes AFFO-16 already ran (CPU; same seeds, no policy): category and instance of every object
source envs/server/robocasa365_env.sh && PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/record_objects.py \
    --out $W/runs/robocasa365_eval/affo19_objects_0_19 --tasks CoffeeSetupMug PickPlaceCounterToCabinet \
    PickPlaceCounterToStove PickPlaceSinkToCounter --conditions A B --stop 20
# tables (CPU, any python with the repo): <D> = $W/runs/robocasa365_eval, O = $D/affo19_summary
python scripts/rc365/summarise_checks.py steps --run 16000=$D/affo19_steps16000_A --run 32000=$D/affo19_steps32000_A \
    --run 48000=$D/affo16_eval_base_48000 --out $O
python scripts/rc365/summarise_checks.py stuck --nact8 $D/affo19_stuck_nact8 --nact4 $D/affo19_stuck_nact4 \
    --reference $D/affo16_eval_base_48000 --out $O
python scripts/rc365/summarise_checks.py instances --new $D/affo19_instances_AB_20_79 --old $D/affo16_eval_base_48000 \
    --objects $D/affo19_objects_0_19/objects.jsonl --out $O
# figures for the weekly review (matplotlib, e.g. the starvla env)
/data/xinyizheng/envs/starvla/bin/python scripts/report/make_base_checks_figures.py --summary $O --nact8 $D/affo19_stuck_nact8 \
    --nact4 $D/affo19_stuck_nact4 --out report/media/weekly_2026_11_23/base_checks
```

Result (2026-11-28; all three runs finished, 3.5 of the 4 GPU hours; details in the record file): (1) condition A, 8 tasks x 20
episodes, success 27/160 (17 %) at 16 000, 59/160 (37 %) at 32 000, 74/160 (46 %) at 48 000 steps; 32 000 -> 48 000 paired
15 only-earlier against 30 only-later, sign test p = 0.036, so still rising after 32 000 (inference, medium confidence).
(2) TurnOffStove 0/20 for both n_act 8 and 4; TurnOnSinkFaucet 6/20 (n_act 8) and 8/20 (n_act 4); most failures reach the
part (stove: 17 of 20 within 8 cm; 7 touched without turning it) rather than stopping short; the n_act=8 rerun matches
AFFO-16 in 39 of 40 outcomes. (3) four pick tasks, 75 episodes per cell (AFFO-16's 20 + new indices 20-74; the job was cut
from 80 to 75 by `EXTRA="episodes=75"` to fit the GPU budget, the folder keeps the name `_20_79`): A 170/300, B 163/300,
paired only-A 47 / only-B 40, p = 0.52, A-B = +2.3 points (95 %: -3.8 to +8.4).

## 12. RoboCasa365 on the Mac and the full dataset (AFFO-24, part of AFFO-22)

**Download of the whole dataset (server, CPU + network, no GPU).** One resumable entrypoint for every RoboCasa365 bundle
(`affordance_vla/data/rc365_fetch.py`; `scripts/rc365/fetch_pretrain_demos.sh` is a wrapper of it and keeps its AFFO-16 command line):

```bash
bash scripts/data/fetch_robocasa365.sh list --all --manifest $W/logs/rc365_full/manifest.json      # sizes only (410 bundles, 501 GB)
nohup bash scripts/data/fetch_robocasa365.sh --all --jobs 4 --manifest $W/logs/rc365_full/manifest.json \
    > $W/logs/rc365_full/fetch_<stamp>.log 2>&1 &    # resumes by running the same command again; skips bundles that exist
```

Options: `--split pretrain|target|all`, `--source human|mg|all`, `--category atomic|composite|all`, `--max-gb N`, `--jobs N` (<= 4),
task names. Refuses when the NAS would drop below 10 % free. Output: `$W/data/robocasa365/v1.0/<split>/<category>/<Task>/<date>[/mg/...]/lerobot`.

**Downloaded in full (2026-11-30).** Started 12:29 UTC, finished about 18:51 UTC: all 383 missing bundles (439.4 GB) fetched,
size-checked and unpacked, 0 failures; with the 62 GB already there, all 410 bundles (501 GB) are on the NAS as `lerobot/`
folders and no `lerobot.tar` is left. NAS afterwards: 5.9 TB free of 42 TB (87 % used). Log: `$W/logs/rc365_full/fetch_20261130T122935Z.log`.

**RoboCasa365 simulator on the Mac (CPU, MuJoCo window).** It runs inside the project's one Mac env `affordance-vla-sim`
(Python 3.10, MuJoCo 3.2.3, numpy 1.24.4); nothing is installed into it: the pinned robosuite 1.5.2 (`5ce6643`) and RoboCasa
1.0.1 (`7bfc60c`) sources, the assets and 3 small packages sit under `third_party/rc365/` and are put in front of the env with
`PYTHONPATH` by `rc365.sh` only (`affordance_vla/sim/rc365_compat.py`). Set up once (about 25.6 GB on disk, 11 GB download):

```bash
bash envs/local/setup_sim_env.sh                     # the project's Mac env (once)
bash envs/local/setup_rc365_assets.sh                # code + assets + 3 packages; stops below 35 GB free; re-run resumes
bash scripts/local/fetch_rc365_data.sh               # pretrain human demonstrations of the 8 tasks (0.8 GB); target ones only within 30 GB in total
```

Test-level commands (from the repository root; defaults in `configs/sim/rc365_local.yaml`, `--set key=value` overrides):

```bash
bash scripts/local/rc365.sh list-demos
bash scripts/local/rc365.sh demo --task TurnOffStove --episode 0 --labels          # MuJoCo window, 20 Hz, labels drawn, stages explained
bash scripts/local/rc365.sh shot --task OpenDrawer --episode 0 --out still.png     # the still of the touch, no window
bash scripts/local/rc365.sh check-labels --task TurnOffStove --episode 0           # Mac labels against the server's extract_v1 record
bash scripts/local/rc365.sh check-render --task TurnOffStove --episode 0           # rendered state against the recorded video (PSNR)
bash scripts/local/rc365_report_media.sh                                           # everything the appendix notebook shows
python scripts/report/build_mac_robocasa_sim.py report/experiments/2026-11-30_mac_robocasa_sim.ipynb
```

The labels are simulator truth (ORACLE), computed by `affordance_vla/sim/rc365_label_episode.process`, the function of the server
extraction (`scripts/data/rc365_extract.py` imports it; output checked byte-identical on two episodes before and after the move).
For `check-labels` the server's records of the episodes compared must be in `runs/rc365_labels/extract_v1/episodes/`
(`scp` them from `$W/runs/rc365_labels/extract_v1/episodes/`). Policy rollouts are section 14 (AFFO-25).

## 13. Closed-loop simulator tests without a window (Mac, CPU; AFFO-34)

Controller -> simulator -> task goal check, step by step (nothing replayed), offscreen frames from MuJoCo's own renderer, so no
window and no `mjpython`. One shared runner (`affordance_vla/sim/closed_loop.py`), config `configs/sim/closed_loop.yaml`,
results to a new folder under `runs/closed_loop/` (never overwritten). Env `affordance-vla-sim`, repository root, at most 2 simulator processes.

```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH
python scripts/local/closed_loop.py libero-grasp --suite libero_object_swap --task 2 --shift 0.04   # one task; --episodes N, --shift metres
python scripts/local/closed_loop.py libero-curve                    # tasks 0 2 4 x shifts 0/2/4/6 cm x 8 start states, 4 min
bash scripts/local/sim.sh grasp --suite libero_object_swap --task 2   # the same scripted grasp in a MuJoCo window (a person runs this)
python scripts/report/build_closed_loop_sim_tests.py report/experiments/2026-11-30_closed_loop_sim_tests.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace report/experiments/2026-11-30_closed_loop_sim_tests.ipynb   # 1 min
```

Result (2026-11-30, run `libero_curve_main`, 96 episodes; table in `report/media/weekly_2026_11_30/closed_loop/libero_curve_full.json`):
the scripted grasp to the ORACLE plan's contact points on `libero_object_swap` tasks 0, 2, 4: shift 0 cm 24/24, 2 cm 16/24, 4 cm 0/24,
6 cm 0/24; every failure is a miss (object not held after the lift). Unperturbed over all ten tasks (5 start states): 45/50, task 9 0/5
(carried, ends outside the basket; not diagnosed). RoboCasa365 (execute by the interaction labels) is the second part of AFFO-34 (AFFO-24 reached `main` on 2026-11-30).

## 14. Policy rollouts on the Mac, three-way check, small results (Mac, CPU, network; AFFO-25)

No GPU, no model on the Mac. All three are Mac commands from the repository root (`export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH`).

```bash
bash scripts/local/sync_status.sh [--json]            # read-only: Mac clone / GitHub / server `main`, uncommitted changes, unmerged agent/* branches
bash scripts/local/fetch_results.sh --dry-run         # how many files / MB of the server's runs/ would come (rules: configs/local/fetch_results.yaml)
bash scripts/local/fetch_results.sh                   # fetch them into <main clone>/runs/ (no deletion; same-size files skipped; > 1 GB needs --allow-large)
bash scripts/local/rc365.sh list runs/robocasa365_eval/<run>                                  # recorded rollouts (AFFO-20 record_states)
bash scripts/local/rc365.sh rollout runs/robocasa365_eval/<run> --task OpenDrawer --episode 0 --given moved             # MuJoCo window
bash scripts/local/rc365.sh rollout runs/robocasa365_eval/<run> --task OpenDrawer --episode 0 --given moved --out clip.mp4   # no window
bash scripts/local/rc365.sh record-fake --task OpenDrawer --episode 0             # FAKE rollouts (true + moved plan) from a demonstration -> runs/rc365_rollout_fake
python -m pytest tests/localsync tests/sim/test_rc365_rollout.py -q
```

`rollout` rebuilds the scene from the recorded `model.xml.gz` / `ep_meta.json` and sets `states.npz` state by state (as `demo` does); the plan
of the latest policy query is drawn (green = true contact, red = the moved plan given, grey = offset, orange / blue / green / purple =
approach / closing line / motion / turn) and the terminal narrates queries, gripper events and the result. `record-fake` writes the same
folder layout from a demonstration and marks it (`fake` in `episode.json`); it exists to test the viewer and is not a policy result.
Needs `pyarrow` (added to `envs/local/requirements_sim.txt`) to read the demonstration's actions.

## 15. One server environment (decision 24B, AFFO-33 first part; server, CPU only)

Record: `docs/vla/2026-11-30_VLA_branch_服务器环境合并.md`. One conda env, `/data/xinyizheng/envs/affordance-vla`, in place of
`starvla`, `robocasa365`, `libero` and `hot3d` (kept as they are until the project lead lets them go; no script points to the
new env yet). Base = the starvla pins; the simulators' own pins that conflict with them (RoboCasa365: numpy 2.2.5, mujoco 3.3.1,
robosuite 1.5.2, lerobot; LIBERO: numpy 1.24.4) are in directories next to the env and reach `PYTHONPATH` only through
`project_env.sh rc365` / `libero*`. No GPU is used.

```bash
bash envs/server/setup_project_env.sh                 # once: env + $W/cache/rc365_pydeps + $W/cache/libero_pydeps (about 9 GB)
source envs/server/project_env.sh                     # training, policy server, pytest, HOT3D
source envs/server/project_env.sh libero-pro          # LIBERO-PRO (libero: the LIBERO checkout); one of libero*, rc365 per shell
source envs/server/project_env.sh rc365               # RoboCasa365; $LIBERO_PYTHON, $RC365_PYTHON are the same interpreter

# equivalence checks: the same command under the old env script (OLD) and under project_env.sh (NEW), then compare
O=$W/runs/affo33_env_check
C="scripts/env_check/capture.py"
source envs/server/libero_pro_env.sh && "$LIBERO_PYTHON" $C libero --out $O/old/libero                 # 128 steps of a logged LIBERO-PRO episode
source envs/server/robocasa365_env.sh && "$RC365_PYTHON" $C rc365-demo --out $O/old/rc365_demo         # renders + action replay of 3 tasks x 2 demos
source envs/server/robocasa365_env.sh && "$RC365_PYTHON" $C rc365-eval --out $O/old/rc365_eval         # AFFO-16 evaluation scenes, fixed actions
source envs/server/hot3d_env.sh && python $C hot3d --out $O/old/hot3d                                  # the AFFO-11 demo
/data/xinyizheng/envs/starvla/bin/python $C train-batches --out $O/old/train                           # first 3 batches of the starVLA loader
source envs/server/project_env.sh libero-pro && python $C libero --out $O/new/libero                   # ... and the same five under NEW:
source envs/server/project_env.sh rc365 && python $C rc365-demo --out $O/new/rc365_demo                #     rc365-eval, hot3d (no flavour),
python $C train-batches --out $O/new/train                                                             #     train-batches (no flavour)
python scripts/env_check/compare.py $O/old/libero $O/new/libero                                        # every array: identical or the largest difference
# label extraction on a small slice (2 simulator processes), compared without the timings
env PYTHONPATH=. "$RC365_PYTHON" scripts/data/rc365_extract.py --config configs/env_check/rc365_extract_small.yaml --set out=runs/affo33_env_check/old/extract
python scripts/env_check/compare.py $O/old/extract $O/new/extract --ignore-key seconds out overrides
```

Results of the first comparison (2026-11-30): training batches, LIBERO-PRO replay (with numpy 1.24.4), RoboCasa365 renders,
evaluation scenes, label extraction and the HOT3D numbers are byte-identical; the exceptions and the rest are in the record.

## 16. 3D interaction descriptor, "interaction sphere" (Pipeline v4 step 1 (5), AFFO-32; server, CPU only)

Record: `docs/vla/2026-12-01_VLA_branch_第1步_3D交互描述子.md`. No GPU, no VLA training. Replay needs the `robocasa365` env
(`envs/server/robocasa365_env.sh`); checks, encoder and charts run in the `starvla` env (numpy, scipy, torch, matplotlib).
Settings in `configs/rc365_interaction/`; outputs on the NAS (`$W/runs/rc365_interaction/`). At most 6 replay processes while an AFFO-20
evaluation runs (`~/vid_tokenizer/queue/running`), 12 otherwise. Fitting uses pretrain events only; target events are queries.

```bash
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
# one demonstration with its sphere drawn (offscreen, software rendering; stills + mp4 under report/media/weekly_2026_11_30/interaction_sphere/demo)
"$RC365_PYTHON" scripts/data/rc365_interaction_extract.py --config configs/rc365_interaction/extract.yaml   # all 1708 events, ~2 h at 6 processes, resumable
"$RC365_PYTHON" scripts/data/rc365_interaction_overlay.py --task OpenDrawer --split pretrain --episode 0 --mode video --radius 0.10
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
/data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_check.py   --config configs/rc365_interaction/check.yaml     # checks 1-3, ~15 min
/data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_encoder.py --config configs/rc365_interaction/encoder.yaml   # A2, ~30 min at 4 threads
/data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_charts.py  --config configs/rc365_interaction/charts.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_view3d.py  --config configs/rc365_interaction/figures.yaml --set radius=0.10
```

| Run | Settings | Result |
| --- | --- | --- |
| `interaction_v1` | the 1708 events of `extract_v1` (grasp of an object, first touch of a part), 5 moments t0-20..t0+20, faucet = `handle_joint` | 1708 events, no errors; 1707 usable (1 incomplete window) |
| `check_v1` | radii 5 / 10 cm; sets S1..S5 and plan-only controls; kNN / ridge / MLP | radius r10 (0.679 against 0.661, leave-one-kitchen-out); objects: 103 of 104 pretrain grasps are mug handles, not decidable; parts: geometry alone below point + direction (0.86 against 0.94 leave-one-kitchen-out), S1-S4 + plan 0.92 against 0.87 on target kitchens; closing line no gain |
| `encoder_v1` | PointNet on S1 point set, supervised contrastive, 40 epochs, 3 seeds, variants `s1` and `s1_side` | parts: 0.91 [0.89, 0.93] on target kitchens (plan-only 0.87), closing line 16-17 deg (plan-only 11 deg) |
| `rc365_labels/check_v1_affo32` | AFFO-15's label check, same config, rerun | `objects.json`, `parts.json` byte-identical to `check_v1`; `counts.json` only lists more tasks (17 to 72) |
| `objects_v1` | AFFO-36 (27A): the grasps of the 18 pick-and-place tasks (`extract_objects_v1`, human demonstrations), descriptor replay, 5 moments | 2549 events, no errors; with `interaction_v1` 3157 events: pretrain library 1902, target queries 1255, shared kitchens 0, shared instances 0; mug grasps: all handle, no body (`rc365_mug_body_count.py`) |
| `check_objects_{cat,shape}_v1` | checks 1-3 on object groups: 31 category groups (r05) / 5 shape classes (r10); `groups_*.yaml` | shape, unseen kitchens: S1 0.88 [0.86, 0.90] against plan_base 0.66, plan_target 0.73; category: 0.64 against 0.54 / 0.55; closing line: no gain (19 deg against 22 / 9 deg) |
| `encoder_objects_{cat,shape}_v1` | A2 on the object groups, 3 seeds (tables list seed 0) | shape 0.93 [0.91, 0.94] on target; category 0.67; closing line 25-28 deg, worse than plan_base 22 deg |

Object family (AFFO-36, 27A; record `docs/vla/2026-12-02_VLA_branch_第1步_物体族交互描述子.md`), same environments; `W` as above:

```bash
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
"$RC365_PYTHON" scripts/data/rc365_extract.py --config configs/rc365_labels/extract_objects.yaml                    # grasp events of the 18 pick-and-place tasks
"$RC365_PYTHON" scripts/data/rc365_interaction_extract.py --config configs/rc365_interaction/extract_objects.yaml --set workers=6   # descriptors
PY=/data/xinyizheng/envs/starvla/bin/python; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for k in category shape; do
  $PY scripts/data/rc365_object_groups.py     --config configs/rc365_interaction/groups_$k.yaml
  $PY scripts/data/rc365_interaction_check.py   --config configs/rc365_interaction/check_objects_$k.yaml
  $PY scripts/data/rc365_interaction_encoder.py --config configs/rc365_interaction/encoder_objects_$k.yaml
  $PY scripts/data/rc365_interaction_charts.py  --config configs/rc365_interaction/charts_objects_$k.yaml
done
$PY scripts/data/rc365_object_group_chart.py --config configs/rc365_interaction/group_chart.yaml
```

## 18. Closed-loop bar drawers: interaction record and interaction-sphere sweep (AFFO-45, first part of AFFO-43; server, CPU only)

> On `main` this section has only the record, figures and commands (VLA Lead, 2026-12-08). The code it runs is on branch `agent/vla-engineer/affo-45`, which also carries AFFO-20 (section 17 there, still under review); both come to `main` together once AFFO-20 is accepted. Run the commands from a checkout of that branch.

Record: `docs/vla/2026-12-07_VLA_branch_环形把手抽屉_记录与交互球.md`. The ground-truth record (part, two candidate grasps, motion, feasibility, g\*) of
a closed-loop-bar drawer, and the clearance of an arm-less gripper proxy swept along the whole travel of every such drawer in the 102 OpenDrawer
pretrain demonstrations (initial states only). CPU only, at most 12 processes (default 8). Settings: `configs/rc365_ring_drawer/{candidates,sweep_v1}.yaml`
(candidates g1, g2\_post\_pos, g2\_post\_neg, g2\_over; q\* = opened fraction 0.97; step 1 cm; feasible above 0 cm clearance).

```bash
source envs/server/project_env.sh rc365; export PYTHONPATH="$PYTHONPATH:$W/repos/starVLA_rc365:."
# 1. every scene: scene table, summary, distribution figure, recommended scenes with overlays  -> $W/runs/rc365_ring_drawer/sweep_v1/
"$RC365_PYTHON" scripts/rc365/ring_sweep.py --config configs/rc365_ring_drawer/sweep_v1.yaml          # 102 scenes, 8 processes
"$RC365_PYTHON" scripts/rc365/ring_sweep.py --config configs/rc365_ring_drawer/sweep_v1.yaml --table-only   # table, figure, overlays from the saved scenes/
# 2. one scene: record JSON (+ overlay.png)    -> $W/runs/rc365_ring_drawer/sweep_v1/scenes/ep0043/{record.json,overlay.png}
"$RC365_PYTHON" scripts/rc365/ring_record.py --episode 43
# checks: the handle model can be chosen (one scene rebuilt with other handles), the merge did not change the oracle plan
"$RC365_PYTHON" scripts/rc365/ring_handle_control.py --episode 43 --models CabinetHandle004 CabinetHandle016 CabinetHandle012
"$RC365_PYTHON" scripts/rc365/dump_oracle_plan.py --out $W/runs/rc365_ring_drawer/merge_check/after   # then cmp with the same call on origin/main
```

`sweep_config.yaml` in the output folder is the resolved configuration (with the git commit); `scenes/ep*.json` hold the per-scene rows, records and
curves; `scene_table.csv` (one row per scene), `handles.csv` (one row per handle model), `summary.json`, `picks.json`, `clearance_distribution.png` and
`overlays/` are the report; the small ones are copied to `report/media/weekly_2026_12_07/ring_drawer_demo/sweep/`. Nothing is random (the geometry is
read from the replayed initial state); the seed in the config is 0 and unused.

## 19. Affordance module: dense map labels, decoding and the round trip (AFFO-52, S1-1 of AFFO-49; server, CPU only)

> Merged into `main` with its code by VLA Lead on 2026-12-08, after the second review of AFFO-52; S1-2 (AFFO-53) is section 20. Record: `docs/vla/2026-12-08_VLA_branch_affordance模块_S1-1.md`.

The module is `affordance_vla/affordance/` (numpy only; no starVLA, RoboCasa, robosuite or MuJoCo: a test imports it in a fresh interpreter and checks).
The RoboCasa side is an adapter outside it (`affordance_vla/sim/rc365_afford_*.py`). CPU only, at most 12 simulator processes. Settings:
`configs/affordance/{s1_1_labels_v2,s1_1_labels_v3,splits_v1}.yaml`. Outputs: `$W/runs/affordance_module/s1_1_labels_v2/` (v2) and `s1_1_labels_v3/` (v3, below) (`samples/`, `roundtrip_v1/`, `overlays/`,
`overlays_pixel/`, `scene_demo/`), each with its resolved configuration and git commit; nothing is overwritten (a new run takes a new `name`/`out`).
`s1_1_labels_v1` is an aborted partial run (clipped-heatmap labels, replaced by the ray labels of v2 after the first checks); it is not used.

```bash
source envs/server/project_env.sh rc365; export PYTHONPATH="$PWD:$PYTHONPATH"; R=$W/runs/affordance_module/s1_1_labels_v2
# 1. labels: replay the demonstrations, render the two cameras, paint the dense maps, write the true records (871 samples, ~25 min, 12 processes)
"$RC365_PYTHON" scripts/affordance/gen_labels.py --config configs/affordance/s1_1_labels_v2.yaml
# 2. splits: fill the unseen-kitchen layouts and held-out part models into configs/affordance/splits_v1.yaml (rule in the script; commit the result)
"$RC365_PYTHON" scripts/affordance/make_splits.py --run $R --write
# 3. round trip: true maps -> decode -> record vs the true record, six variants, tables by part type / category / split   (~5 min, 12 processes)
"$RC365_PYTHON" scripts/affordance/roundtrip.py --run $R                 # -> $R/roundtrip_v1/{rows.csv,tables.json,templates.json}
"$RC365_PYTHON" scripts/affordance/report_tables.py --run $R --out $R/roundtrip_v1/report   # Markdown / CSV tables
"$RC365_PYTHON" scripts/affordance/make_figures.py --run $R --out $R/roundtrip_v1/report    # two charts
"$RC365_PYTHON" scripts/affordance/closing_diagnosis.py --run $R         # why 2D angle + depth loses the 3D closing line -> roundtrip_v1/closing_diagnosis.csv
# 4. overlays: 2 per part type and per object category (12 most frequent); pixel_3d by default, --variant pixel for the 2D-only decode
"$RC365_PYTHON" scripts/affordance/draw_overlays.py --run $R --per 2
# one scene: dense map, decoded record JSON (with provenance and decode log) and overlay (from a generated sample; no simulator needed) ...
python scripts/affordance/scene_demo.py --sample $R/samples/pretrain_OpenDrawer_0001 --templates $R/roundtrip_v1/templates.json --out $R/scene_demo/OpenDrawer_0001
# ... or straight from a demonstration (replays it)
"$RC365_PYTHON" scripts/affordance/scene_demo.py --task OpenDrawer --split pretrain --episode 1 --out $R/scene_demo/OpenDrawer_0001_replay
# tests (the module's tests need no simulator)
pytest tests/affordance -q
```

Nothing random: the sample selection is evenly spaced over sorted (layout, episode) lists, surface points use seed 0 (`seed` in the config). The simulator's
rendering is software OpenGL (deterministic on one machine, not guaranteed across machines). The small outputs (overlays, charts, tables) are copied to
`report/media/weekly_2026_12_07/affordance_module/`.

### 19b. v3 (after the AFFO-52 review): every labelled instance in the frame, contact-depth layer, a "far" main frame

Record: `docs/vla/2026-12-08_VLA_branch_affordance模块_S1-1.md` §11. Same 871 samples as v2, two frames each (`far`: last step before the grasp event with the fingertip
midpoint >= 15 cm from the demonstrated contact; `lead30`: 30 steps before the event, as v2), 1742 frames. `all_instances`, `cdepth` and the frame list are config switches,
default off: `s1_1_labels_v2.yaml` still reproduces v2. The templates for the instances that are not the demonstrated one are fitted on `pretrain` events only
(`instance_templates_v1.json`, committed). Output: `$W/runs/affordance_module/s1_1_labels_v3/` (`samples/<name>/{far,lead30}/`, `roundtrip/`, `overlays/`); logs `$W/logs/affo52_*_v3.log`.
Use `"$RC365_PYTHON"` for the generator (plain `python` has no robocasa).

```bash
source envs/server/project_env.sh rc365; export PYTHONPATH="$PWD:$PYTHONPATH"; R=$W/runs/affordance_module/s1_1_labels_v3
# 0. templates (no simulator; already committed as configs/affordance/instance_templates_v1.json; refit only to change the rule)
python scripts/affordance/fit_instance_templates.py
# 1. labels: 871 samples x 2 frames, ~29 min, 12 processes (resumable: a frame with targets.json is skipped)
"$RC365_PYTHON" scripts/affordance/gen_labels.py --config configs/affordance/s1_1_labels_v3.yaml
# 2. round trip: 12 variants (pixel / 1 view / 3D layers / 16 px, each also reading the contact-depth layer *_cd), per target and per frame   (~2 min, 12 processes)
python scripts/affordance/roundtrip_scene.py --run $R --workers 12      # -> $R/roundtrip/{target_rows,frame_rows,summary}.csv, templates.json
python scripts/affordance/report_tables_scene.py --run $R               # -> $R/roundtrip/tables.md
# 3. overlays: green = demo truth, yellow = template truth, red = decoded (pixel_3d_cd); 2 per part type and per object category, both frames
python scripts/affordance/draw_overlays_scene.py --run $R --per 2 --objects 6
# 4. one frame: maps, decoded records (JSON) and overlays; the v2 script reads a v3 frame folder (checked by VLA Lead at the review)
python scripts/affordance/scene_demo.py --sample $R/samples/pretrain_OpenDrawer_0097/far --templates $R/roundtrip/templates.json --variant pixel_3d --out $R/scene_demo_v3/OpenDrawer_0097_far
# tests (no simulator)
pytest tests/affordance -q
```

Nothing random. The first launch of step 1 used a python without robocasa and failed on every sample without writing data (`errors_first_launch_no_robocasa/`); the run in `samples/` is the second launch.
The v2 scripts (`roundtrip.py`, `report_tables.py`, `draw_overlays.py`, `scene_demo.py`, `make_figures.py`) read the v2 sample layout and are unchanged; `roundtrip_scene.py` imports `tags` from `roundtrip.py`.

## 20. Interface diagnostics: Q1 re-score and Q7 open-loop gain (AFFO-53, S1-2 of AFFO-49; server)

> On `main` this section has only the record, figures and commands (VLA Lead, 2026-12-08). The code it runs is on branch `agent/vla-engineer/affo-53`, which also carries AFFO-20 (section 17 there, still under review); both come to `main` together once AFFO-20 is accepted. Section 13 on that branch is this section. Section 19 is reserved for AFFO-52 (S1-1).

Record: `docs/vla/2026-12-08_VLA_branch_affordance模块_S1-2接口诊断.md`. Does the additive plan interface of AFFO-20 use the plan?
Q1 re-scores AFFO-20's evaluation logs with every episode in the denominator (CPU, no rerun); Q7 gives the AFFO-20
checkpoints (R1, R2: route A; R3: route D) the same frame with another plan and compares the change of the output with the
change of the label (gamma, cosine, against a random-direction control of the same size). Nothing of AFFO-20 is changed:
the old tables are recomputed from the same records (`q1_old_scoring.json`). Outputs: `$W/runs/affordance_module/s1_2_diag_v1/`
(`q1/`, `q7/`, `merged/`); configs `configs/s1_2/q1.yaml`, `configs/s1_2/q7.yaml` (the Q7 thresholds are in it, fixed before any
number existed). Shared function: `affordance_vla/analysis/edit_effect.py` (numpy only; S2-2 and S3-1 use it).

```bash
# Q1 (CPU): the planned contact of every evaluation episode (one simulator reset each, ~10 min on 8 processes), then the re-score (seconds)
source envs/server/robocasa365_env.sh; export PYTHONPATH=$W/repos/starVLA_rc365:$PWD
"$RC365_PYTHON" scripts/rc365/s1_2_q1_contacts.py --config configs/s1_2/q1.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q1_rescore.py --config configs/s1_2/q1.yaml     # -> q1/q1_tables.md, q1_summary.json
# Q7 (CPU): merge the 4k and 8k adapters; choose snapshots and other real targets (simulator replay); frames, labels and edits
bash scripts/rc365/s1_2_q7_merge.sh
"$RC365_PYTHON" scripts/rc365/s1_2_q7_alternates.py --config configs/s1_2/q7.yaml
PYTHONPATH=$W/repos/starVLA_rc365:. /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q7_frames.py --config configs/s1_2/q7.yaml
# Q7 (GPU, one job, at most infer.budget_minutes): the policy on every snapshot variant
bash scripts/server/submit_queue_job.sh 164 s1_2_q7 30000 1 "cards=0 1 2 3 5" -- bash $PWD/scripts/rc365/run_s1_2_q7_gpu.sh
# Q7 (CPU): gain, cosine, blank-image result, control difference, branch; then the figures of the weekly section
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q7_report.py --config configs/s1_2/q7.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_plot_diagnostics.py
```

Cost and result: Q1 about 10 minutes of CPU; Q7 alternates about 9 minutes on 6 processes, frames about 2 minutes, GPU job
`164_s1_2_q7` about 16 minutes on one card (0.27 GPU hours; budget 1 hour). The first alternates pass (8-30 cm, workspace margin
5 cm) found no other target in OpenDrawer, SinkToCounter and CounterToStove; the config now has 8-70 cm and 15 cm, the first-pass
files are kept in `q7/snapshots_first_try/`. `run_record.json` in the output folder holds the commit, seeds and queue times.

## 21. Map heads on frozen VLM features: regression vs 8 x 8 grid vs 16 x 16 dense (AFFO-54, S2-1 of AFFO-49; server, CPU labels, GPU about 0.8 h)

> Merged into `main` with its code by VLA Lead on 2026-12-08 after the review of AFFO-54; S2-2 (AFFO-55) will be section 22.
> Review checks (VLA Lead, outputs in `$W/runs/affordance_module/affo54_accept/`): 6 label samples regenerated at the recorded
> commit `a148540` are byte-identical (108 files); the S1-1 v3 round trip rerun with this code is byte-identical; the eval
> rerun from the delivered predictions gives every number of `eval/tables.md` again (two cosmetic differences: one heading
> was reworded before the commit, and the "12 most frequent object categories" table picks among categories tied at n = 10,
> so its rows can change between runs; decoded confidences differ below 3e-4 in 1.8 % of rows, BLAS-level float noise).
> With the true contact depth swapped in for the heads' own (`affo54_accept/oracle_depth/`), the 3 cm hit rate on the main
> split goes from 16.0 to 46.9 % (dense) and from 6.2 to 18.1 % (grid): the contact depth along the ray, predicted from RGB
> features alone (test error 4.8 cm, training frames 1.2 cm), is what limits the 3D numbers.

Record: `docs/vla/2026-12-09_VLA_branch_affordance模块_S2-1_map头对比.md`. Three heads read the same cached, frozen Qwen3-VL-4B vision
features (two third-person views) plus a frozen instruction embedding and output the interactable score, 3D closing line,
approach direction, contact depth and confidence; every output is decoded by the module's decoder into `interaction_record/v1`.
Labels: `configs/affordance/s2_1_labels_v1.yaml` (1973 samples, frames `far30` (main), `far15`, `lead30`, 224 px, the S1-1 adapter
unchanged). Heads: `configs/affordance/s2_1_heads.yaml`. Code: `affordance_vla/affordance/heads/` (torch + numpy only, outside the
module core), `scripts/affordance/s2_1_*.py`, queue wrappers `run_s2_1_{features,train}_gpu.sh`. Outputs:
`$W/runs/affordance_module/s2_1_labels_v1/` (`samples/`, `roundtrip/`) and `$W/runs/affordance_module/s2_1_heads_v1/`
(`cache/`, `heads/`, `preds/`, `eval/`, `overlays/`, `scenes/`; `cache_config.json`, `train_record.json`, `cache/features_record.json`
hold the resolved config, commit and seeds). Logs: `$W/logs/affo54_*.log`, queue logs `164_s2_1_{features,train}.log`.

```bash
source envs/server/project_env.sh; export W=/mnt/nas/xinyizheng/affordance_vla PYTHONPATH="$PWD:$PYTHONPATH:$PWD/scripts/affordance"
# 1. labels (CPU, 12 processes, ~85 min) and their round trip (CPU, ~8 min) with the S1-1 tools
"$RC365_PYTHON" scripts/affordance/gen_labels.py --config configs/affordance/s2_1_labels_v1.yaml
"$RC365_PYTHON" scripts/affordance/roundtrip_scene.py --run $W/runs/affordance_module/s2_1_labels_v1 --workers 10
"$RC365_PYTHON" scripts/affordance/report_tables_scene.py --run $W/runs/affordance_module/s2_1_labels_v1   # -> roundtrip/tables.md
# 2. cache (CPU), frozen features (GPU job, ~6 min), three heads x 3 seeds (GPU job, ~26 min)
"$RC365_PYTHON" scripts/affordance/s2_1_build_cache.py --config configs/affordance/s2_1_heads.yaml --workers 12
bash scripts/server/submit_queue_job.sh 164 s2_1_features 16000 1 "cards=0 2 3 1" -- bash $PWD/scripts/affordance/run_s2_1_features_gpu.sh
bash scripts/server/submit_queue_job.sh 164 s2_1_train 16000 1 "cards=0 2 3 1" -- bash $PWD/scripts/affordance/run_s2_1_train_gpu.sh
# 3. decode + score every head (CPU, under 15 min), tables with the Protocol O pass line, overlays, figures of the weekly section
"$RC365_PYTHON" scripts/affordance/s2_1_eval.py --config configs/affordance/s2_1_heads.yaml --workers 12
"$RC365_PYTHON" scripts/affordance/s2_1_tables.py --config configs/affordance/s2_1_heads.yaml      # -> eval/tables.md, eval/summary.json
"$RC365_PYTHON" scripts/affordance/s2_1_overlays.py --config configs/affordance/s2_1_heads.yaml    # -> overlays/<head>/<type>_<k>.png
"$RC365_PYTHON" scripts/affordance/s2_1_figures.py --config configs/affordance/s2_1_heads.yaml
# 4. one scene end to end: learned map, decoded interaction_record/v1 JSON and overlay (CPU, seconds)
"$RC365_PYTHON" scripts/affordance/s2_1_scene.py --config configs/affordance/s2_1_heads.yaml --sample target_OpenDrawer_0015 \
    --frame far30 --head dense --seed 0 --out $W/runs/affordance_module/s2_1_heads_v1/scenes/OpenDrawer_0015_dense   # overlay.png, records.json, maps.npz
```

Cost: GPU 355 s (features) + 1538 s (training) = 0.53 h for the final runs; with the earlier small trial runs in the queue about
0.8 h (budget 3 h). Result (far30 frame, unseen kitchen + instance, 541 frames, mean of 3 seeds): 3 cm hit rate 1.2 / 6.2 / 16.0 %
(regression / grid / dense), named target ranked first 20.3 / 44.5 / 62.7 % (chance 14.8 %). Protocol O pass line **not passed**:
dense beats regression by 14.8 points but the 8 x 8 grid by only 9.8 points (threshold 10).

## 21b. Stage 2 in pictures: visualisation bundle and notebook (AFFO-57, sub-issue of AFFO-49; server CPU for the bundle, Mac for the notebook; no GPU)

> Merged into `main` by VLA Lead on 2026-12-08 after the project lead confirmed the figures on AFFO-57 (choice A, with the
> figure 1 and figure 17 fixes of `dde033d`); numbered 21b, next to the S2-1 run it draws, so that section 22 stays for S2-2 (AFFO-55).

Record: `docs/vla/2026-12-08_VLA_branch_affordance模块_S2可视化.md`. Figures of what stage 2 trained (overview, supervision signals) and
learned (layer-by-layer maps, 3D scenes, error plots, a gallery of dense-head hits and misses, training curves) on the real data of
S2-1 (AFFO-54, read only), plus the interface part of S2-2: a schematic of the four injection routes and the edit-effect figure from
S1-2's R2 run (labelled "R2 (S1-2)", read only; AFFO-55 had not delivered). Config: `configs/affordance/s2_viz.yaml`. Code:
`affordance_vla/viz/` (matplotlib/plotly, numpy-only module untouched), `scripts/affordance/s2_viz_export_bundle.py`,
`scripts/report/build_affordance_stage2_viz.py` (+ `stage2_viz_text.py`, the captions), weekly section
`scripts/report/weekly_2026_12_07_affordance_stage2_viz.py`. Outputs: `report/media/weekly_2026_12_07/affordance_stage2_viz/`
(PNG figures, `scene3d_drawer_interactive.html`, `bundle/` = 4.3 MB of data) and `report/experiments/2026-12-08_affordance_stage2_viz.ipynb`.

```bash
# 1. the bundle (server, CPU, reads $W/runs/affordance_module/{s2_1_heads_v1,s2_1_labels_v1,s1_2_diag_v1/q7}; git add the bundle afterwards)
source envs/server/project_env.sh; export W=/mnt/nas/xinyizheng/affordance_vla PYTHONPATH="$PWD:$PYTHONPATH"
python scripts/affordance/s2_viz_export_bundle.py --config configs/affordance/s2_viz.yaml
# 2. the figures and the executed notebook (Mac, env affordance-vla-sim, reads only the bundle, ~20 s)
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_affordance_stage2_viz.py
# later, S2-2's edit effect: export a bundle of its Q7-format run, then build from it (the figures take any Q7 bundle)
python scripts/affordance/s2_viz_export_bundle.py --config configs/affordance/s2_viz.yaml --set q7_run=<S2-2 run dir> --set q7_ckpt=<checkpoint> --set bundle=<new bundle dir>
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_affordance_stage2_viz.py --bundle <new bundle dir>
```

Cost: no GPU. Not a result: the figures show the S2-1 numbers (3 cm hit rate 1.2 / 6.2 / 16.0 %, regression / grid / dense, far30, unseen
kitchen + instance) and the S1-2 numbers (gamma 0.56 real edit, 0.51 random control, R2 12k) in pictures.

## 22. Plan injection routes: additive, FiLM, map token, drawn on the image (AFFO-55, S2-2 of AFFO-49; server)

> On `main` this section has only the record, figures and commands (VLA Lead, 2026-12-09, after acceptance). The code it runs is on branch
> `agent/vla-engineer/affo-55` (from `agent/vla-engineer/affo-53`, so it carries AFFO-20 and AFFO-53); it comes to `main` with AFFO-20.
> Section 14 on that branch is this section. The acceptance recomputations and one correction are in section 10 of the record.

Record: `docs/vla/2026-12-09_VLA_branch_affordance模块_S2-2_注入方式对比.md`. Which way of giving the policy the ground-truth plan makes it follow it?
Four routes on the same base (AFFO-16 `steps_48000`), data, counterfactual plans (`p_moved 0.5`, `p_other 0.15`, `seed 42`) and the 12k-step
schedule of AFFO-20: **R2** additive (AFFO-20, route A), **R3** drawn on the images (AFFO-20, route D), **F** FiLM (new), **M** map token (new). R2 and
R3 are the 2000 and 4000-step checkpoints of AFFO-20 (not retrained; `scripts/rc365/s2_2_compare_configs.py` shows the recorded configs differ only
in the `plan` section and `run_id`). F and M train 4000 steps of the 12000-step schedule (`SCHEDULE_STEPS=12000`), checkpoints at 2000 and 4000.
New code: `affordance_vla/heads/rc365_injection.py` (`FiLMInterface`, `MapTokenInterface`, both start at zero), `affordance_vla/plan/rc365_plan_map.py`;
off by default, R0-R3 run as before. Configs: `configs/rc365/s2_2/`. Outputs: `$W/runs/robocasa365_starvla/s2_2_{F,M}/`,
`$W/runs/affordance_module/s2_2_injection_v1/` (`merged/`, `q7/`, `closed_loop/`, `config_compare/`, `run_record.json`).

```bash
# 1. train one route to 4000 steps (GPU, one card, about 2.1-2.4 h; ARM=F or M)
bash scripts/server/submit_queue_job.sh 164 s2_2_train_F 40000 1 "cards=0 1 2 3 5" -- env ARM=F bash $PWD/scripts/rc365/run_s2_2_train_gpu.sh
# 2. open-loop gain on held-out frames, all routes (held-out frames: the human target-split demonstrations; CPU steps first, minutes)
source envs/server/robocasa365_env.sh; export PYTHONPATH=$W/repos/starVLA_rc365:$PWD
"$RC365_PYTHON" scripts/data/rc365_extract.py --config configs/rc365/s2_2/extract_target_picks.yaml          # 120 episodes of 3 pick tasks
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/build_plan_table.py --split target --out plans_target_v1 \
    --sources runs/rc365_labels/extract_v1 runs/rc365_plan/extract_target_picks_v1 \
    --tasks OpenCabinet OpenDrawer TurnOffStove PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceSinkToCounter
"$RC365_PYTHON" scripts/rc365/s1_2_q7_alternates.py --config configs/rc365/s2_2/openloop.yaml
PYTHONPATH=$W/repos/starVLA_rc365:. /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q7_frames.py --config configs/rc365/s2_2/openloop.yaml
bash scripts/rc365/s2_2_merge.sh                                                                             # CPU: fold the LoRA adapters
bash scripts/server/submit_queue_job.sh 164 s2_2_openloop 30000 1 "cards=0 1 2 3 5" -- bash $PWD/scripts/rc365/run_s2_2_openloop_gpu.sh   # about 13 min
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q7_report.py --config configs/rc365/s2_2/openloop.yaml
# 3. closed loop of one route, plan moved 10 cm as plan_eval_A (GPU queue job, 12 simulator clients, about 1.2 h; NAME=R2 R3 F M;
#    one route at a time: two at once is 24 clients, over the limit of 12)
bash scripts/server/submit_queue_job.sh 164 s2_2_eval_F 40000 1 "cards=0 1 2 3 5" -- env NAME=F OVERRIDES="episodes=10" bash $PWD/scripts/rc365/run_s2_2_eval_gpu.sh
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s2_2_closed_loop_report.py --config configs/rc365/s2_2/closed_loop.yaml   # CPU: FR, f, success
# 4. figures of the weekly section, run record, config comparison (CPU)
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s2_2_plot_injection.py
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s2_2_run_record.py
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s2_2_compare_configs.py
# watch one closed-loop episode in the simulator (CPU, renders a video; the true and the moved plan side by side; first 3 episodes of every cell are recorded)
source envs/server/robocasa365_env.sh
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/render_plan_episode.py \
    --states $W/runs/affordance_module/s2_2_injection_v1/closed_loop/s2_2_F_4000_plan_A/states/OpenDrawer_A_true_000 \
    --states $W/runs/affordance_module/s2_2_injection_v1/closed_loop/s2_2_F_4000_plan_A/states/OpenDrawer_A_moved_000 \
    --label "true plan" --label "moved plan" --out $W/runs/affordance_module/s2_2_injection_v1/F_OpenDrawer_000.mp4
```

Cost: training F 2.37 h on one card (1.95 s/step), M 2.07 h (1.76 s/step); open-loop job 0.22 h; closed loop 1.1-1.3 h per route (160 rollouts: 8 tasks x 10
seeds x true and moved plan); 9.73 GPU hours in all (budget 10). Checks (`scripts/rc365/check_injection.py`, 0.03 h): with the interface at zero, loss and
actions equal the base model's. Result: no route's open-loop gain beats the random-direction control by more than 0.04, which means the routes follow a plan in empty space as
much as one on a real object (each edit moves the actions along its own direction; FiLM cosine 0.73 on the control edit, 0.03 projected on the real
one: VLA Lead's check, the delivered reading "FiLM ignores the direction" is withdrawn). FiLM has the highest gain (0.49, control 0.48) and the
highest closed-loop f (0.65 [0.52, 0.82]; paired on the same 80 scenes F - R2 = +0.26 [+0.08, +0.45]), yet reaches within 5 cm of the moved contact in
16% of episodes; the map token barely uses the plan (gain 0.04, f 0.22). The open-loop job loads several
routes in one process: its first run failed on a hook clash (fixed, `tests/rc365/test_s2_2_injection.py`).

## 23. Weekly review of 30 Nov - 6 Dec 2026 and the Mac commands behind it (Mac, CPU; AFFO-41)

The review assembles the sections of the week's tasks; images and clips are linked by path, so the executed notebook is below 100 KB. Every
Mac command of the review is run, offscreen and without a window, by one script that records exit code, time and output in
`report/media/weekly_2026_11_30/run_on_mac/results.json`; the notebook's section 8 shows that file. Env `affordance-vla-sim`, repository root.

```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH
python scripts/report/run_mac_commands_2026_11_30.py --list                 # the commands m1-m20
python scripts/report/run_mac_commands_2026_11_30.py                        # all of them (~30 min, the 96-episode curve is most of it)
python scripts/report/run_mac_commands_2026_11_30.py --only m3 m7           # some; the others' results are kept
python scripts/report/weekly_2026_11_30_figure.py                           # the week's marks on the Pipeline v4 figure
python scripts/report/build_weekly_2026_11_30.py report/2026-11-30_weekly_review.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace report/2026-11-30_weekly_review.ipynb   # ~6 s, no simulator
```

m11-m13 and m15-m20 need the server (`ssh estar`): m11 three-way check, m12 `fetch_results.sh --dry-run` (1.83 GB, above its 1 GB limit, so the full fetch was
not run), m13 `rsync` of AFFO-20's ten evaluation runs without videos (185 MB; used instead of `fetch_results.sh`), m15 lists the recorded rollouts, m16-m19 play two
matched pairs offscreen (OpenDrawer and PickPlaceCounterToStove, episode 0, R2 condition A, true plan and moved plan; clips in `report/media/weekly_2026_11_30/plan_obedience/mac/`),
m20 is `rc365.sh check-frame` (`affordance_vla/sim/rc365_rollout_check.py`) over six rollouts: the plan's base frame (rotation of `mobilebase0_base`, origin at the arm mount
`robot0_link0`, 0.700 m above the body's origin) reproduces the recorded world contact to 0.022 mm at most.
`scripts/data/rc365_interaction_overlay.py` now loads only the states of an episode (`actions=False`), so it also runs on the Mac (m14).

## 23b. Plan content levels: how much of the 3D plan does the policy use? (AFFO-59, S3-1 of AFFO-49; server)

Record: `docs/vla/2026-12-10_VLA_branch_affordance模块_S3-1_3D内容消融.md`. Route F (FiLM) with three plan contents: L1 = `reach_far`, `reach_near`, `kind`; L2 = L1 + `approach`, `closing`;
L3 = all 21 numbers (S2-2's `s2_2_F`, not retrained). One config item zeroes the rest (`framework.plan.keep`; absent = all kept, so R0-R3, F and M are unchanged).

```bash
# 0. code from branch agent/vla-engineer/affo-59 (from affo-55); tests of the mask, the single-field edits, the pose record
/data/xinyizheng/envs/starvla/bin/python -m pytest tests/rc365/test_s3_1_keep.py tests/analysis/test_field_edits.py tests/rc365/test_rc365_pose.py tests/rc365/test_s3_1_scripts.py
# 1. train L1, L2 (GPU queue jobs, 4000 of the 12000-step schedule, checkpoints at 2000 and 4000; about 2.1 h each; give each its own MAIN_PORT when two start together)
bash scripts/server/submit_queue_job.sh 164 s3_1_train_L2 40000 1 "cards=0 1 2 3 5" -- env LEVEL=L2 bash $PWD/scripts/rc365/run_s3_1_train_gpu.sh
bash scripts/server/submit_queue_job.sh 164 s3_1_train_L1 40000 1 "cards=0 1 2 3 5" -- env LEVEL=L1 MAIN_PORT=29511 bash $PWD/scripts/rc365/run_s3_1_train_gpu.sh
bash scripts/rc365/s3_1_merge.sh                                                              # CPU: fold the LoRA adapters; links S2-2's merged L3
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_compare_configs.py                 # acceptance 2: configs differ only in plan.keep and run_id; learning rates
# 2. open loop on S2-2's 148 snapshots (L3 = S2-2's predictions, linked)
ln -s $W/runs/affordance_module/s2_2_injection_v1/q7/predictions/pred_s2_2_F_{2000,4000}.npz $W/runs/affordance_module/s3_1_content_v1/openloop/predictions/
bash scripts/server/submit_queue_job.sh 164 s3_1_openloop 30000 1 "cards=0 1 2 3 5" -- env CONFIG=configs/rc365/s3_1/openloop.yaml bash $PWD/scripts/rc365/run_s2_2_openloop_gpu.sh   # about 11 min
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_openloop_report.py --config configs/rc365/s3_1/openloop.yaml
# 3. single-field edit fidelity on L3 4k (definitions in configs/rc365/s3_1/edits.yaml were committed before the GPU job)
PYTHONPATH=$W/repos/starVLA_rc365:. /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_edit_frames.py --config configs/rc365/s3_1/edits.yaml     # CPU
bash scripts/server/submit_queue_job.sh 164 s3_1_edit_infer 40000 1 "cards=0 1 2 3 5" -- bash $PWD/scripts/rc365/run_s3_1_edit_infer_gpu.sh                   # about 4 min
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_edit_report.py --config configs/rc365/s3_1/edits.yaml
# 4. closed loop of one level, S2-2's condition (plan_eval_A, 8 tasks x 10 seeds, true and moved plan = 160 episodes; 12 simulator processes; ONE closed-loop job at a time)
#    records the gripper pose (trace_quat, first_event_pose) and the simulator states + actions + plan queries of all 10 episodes per cell (record_states 10)
bash scripts/server/submit_queue_job.sh 164 s3_1_eval_L1 40000 1 "cards=0 1 2 3 5" -- env NAME=L1 bash $PWD/scripts/rc365/run_s3_1_eval_gpu.sh                  # about 1.5 h
bash scripts/server/submit_queue_job.sh 164 s3_1_eval_L2 40000 1 "cards=0 1 2 3 5" -- env NAME=L2 bash $PWD/scripts/rc365/run_s3_1_eval_gpu.sh
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_closed_loop_report.py --config configs/rc365/s3_1/closed_loop.yaml    # CPU: success, followed, f, paired, angle errors
# 5. figures of the weekly section and run record (CPU)
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_plot_content.py
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_run_record.py
# watch one closed-loop episode in the simulator (CPU, renders a video; true and moved plan side by side)
source envs/server/robocasa365_env.sh
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/render_plan_episode.py \
    --states $W/runs/affordance_module/s3_1_content_v1/closed_loop/s3_1_L1_4000_plan_A/states/CoffeeSetupMug_A_true_000 \
    --states $W/runs/affordance_module/s3_1_content_v1/closed_loop/s3_1_L1_4000_plan_A/states/CoffeeSetupMug_A_moved_000 \
    --label "true plan" --label "moved plan" --out $W/runs/affordance_module/s3_1_content_v1/videos/L1_CoffeeSetupMug_000.mp4
```

Cost: training L1 2.15 h and L2 2.12 h on one card each (1.9 s/step); edit inference 0.07 h; open-loop job 0.18 h; closed loop 1.25 h per level (160 episodes: 8 tasks x 10 seeds x true and moved plan; L3 is S2-2's run) and 0.63 h for the
L3 true-plan re-run (80 episodes, for the gripper pose only); 7.67 GPU hours in all (budget 8). Result: the three levels cannot be told apart (open-loop gamma at 4k 0.50 / 0.54 / 0.49; closed-loop success with the true plan 46% / 42% / 50%,
f 0.58 / 0.60 / 0.65; paired intervals contain 0); single-field edits of approach, closing and motion on L3 are not heard. Known slips: the first L1 launch collided on the accelerate port (MAIN_PORT added); the L2 job exit code 2 is a bash
read error after run_train_plan_gpu.sh was edited during the run (training finished, exit=0 in its log); the first L3 submission failed in one minute on an unquoted YAML string (fixed in run_s3_1_eval_gpu.sh).

VLA Lead acceptance (2026-12-10, round 1 at `9570652`; check outputs in `$W/runs/affordance_module/affo59_accept/`): `185ef39` is an ancestor of the branch;
pytest 657 passed and ruff clean in a fresh server worktree; no changed file over 221 lines. With `plan.keep` unset the FiLM module gives bit-identical
scale and shift to the module at `185ef39` on S2-2's 4000-step weights for all 592 snapshot plans, and with keep = L1 / L2 it equals the old module on
masked plans (`film_identity.json`); the L3 pose re-run reproduces S2-2's true-plan outcome in 80 of 80 scenes (73 of 80 with the same step count).
The recorded configs of `s3_1_L1` and `s3_1_L2` differ from `s2_2_F` only in `framework.plan.keep`, `run_id` and the bookkeeping paths and commit; the
dataset statistics are identical and the learning rates at step 4000 are equal (7.699e-05 / 3.850e-05 / 7.699e-05). Open loop recomputed from
`pred_*.npz` for all six checkpoints matches the table (e.g. L1 4k real 0.501 / control 0.472, L2 4k 0.536 / 0.509; `gamma_recompute.json`). The edit
definitions (`field_edits.py`, `edits.yaml`) are in `1d67368` (19:41:22), before the edit job (19:41:40) and unchanged since; the final snapshot set was
written before the job. Closed loop recomputed from `episodes.jsonl`: L1 37/80 and 12/80, followed 2 / 11, f 0.58; L2 34/80 and 10/80, 6 / 13, 0.60;
paired L3 - L1 f +0.06 [-0.13, +0.26], L3 - L2 true-plan success +0.075 [-0.01, +0.16] (`closed_loop_recompute.json`); the angle errors are over the
episodes with a first event (approach n = 54-58 of 80). Queue: nine jobs, 7.67 GPU h; the closed-loop jobs ran one at a time with no other closed loop at
the same time; no file in the AFFO-20, 53, 54 or 55 outputs changed. The watch-one-episode command above rendered its video. Only the record, figures,
weekly section and this section are in `main`; the code (derived from `agent/vla-engineer/affo-55`, carrying AFFO-20) stays on
`agent/vla-engineer/affo-59` (`9570652`).

## 24. Residual-depth map head, calibration and the end-to-end closed loop (AFFO-60, S3-2 of AFFO-49; server)

Record: `docs/vla/2026-12-09_VLA_branch_affordance模块_S3-2_端到端.md`. Section number set by VLA Lead at acceptance (section 23 is the weekly review of AFFO-41; S3-1 / AFFO-59 takes 23b).
Two parts. (a) The dense head with a **residual depth** (contact depth = the sensor's surface depth at the cell + a learned residual; `CellHead(residual=True)`,
default off), retrained 3 seeds on S2-1's cache, labels and split, compared on far30 / far15 / lead30 with the confidence calibrated (reliability, ECE,
temperature fitted on validation only). (b) The closed loop **from the image**: two third-person views at the episode start -> frozen S2-1 features -> that head ->
deterministic decode -> the instruction's candidate -> `interaction_record/v1` -> the 21-number plan (frame change explicit, `affordance_vla/plan/rc365_map_plan.py`) -> FiLM F 4k
(`s2_2_F_merged_4000`, AFFO-55), `plan_eval_A`, 8 tasks x the first 10 seeds, true-plan condition, 80 episodes, paired with F 4k's true-plan rows. `kind`, `motion`, `turn` and the plan end come from the
simulator and are marked per episode (`plan.gt_fields`). New code is off by default (`plan.source: predicted`, `residual: true`); S2-1 and AFFO-20 runs resolve as before.
Configs: `configs/affordance/s3_2_heads.yaml`, `s3_2_ref_sensor.yaml`, `configs/rc365/s3_2/closed_loop_pred.yaml`. Outputs: `$W/runs/affordance_module/s3_2_heads_v1/`, `$W/runs/affordance_module/s3_2_end_to_end_v1/`
(each with `run_record.json`).

```bash
source envs/server/project_env.sh   # the affordance environment; the sim steps use envs/server/robocasa365_env.sh
# 1. (CPU) the sensor's depth per cell for every cached frame; S2-1's heads decoded on it (the like-for-like reference)
python scripts/affordance/s3_2_sensor_depth.py --config configs/affordance/s3_2_heads.yaml
python scripts/affordance/s2_1_eval.py --config configs/affordance/s3_2_ref_sensor.yaml
# 2. (GPU, queue, about 10 min) train the residual dense head, 3 seeds; then evaluate and tabulate (CPU)
bash scripts/server/submit_queue_job.sh 164 s3_2_train_heads 16000 1 "cards=0 1 2 3 5 6 7" -- bash $PWD/scripts/affordance/run_s3_2_train_gpu.sh
python scripts/affordance/s2_1_eval.py --config configs/affordance/s3_2_heads.yaml
python scripts/affordance/s3_2_tables.py --config configs/affordance/s3_2_heads.yaml      # tables, ECE, temperature -> eval/s3_2_tables.md
# 3. closed loop: (CPU) render the 80 episode starts, (GPU, 1 min) maps -> records, (GPU queue, about 45 min, 12 sim clients) the 80 episodes
source envs/server/robocasa365_env.sh
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s3_2_render_frames.py --config configs/rc365/s3_2/closed_loop_pred.yaml
bash scripts/server/submit_queue_job.sh 164 s3_2_predict 16000 1 "cards=0 1 2 3 5 6 7" -- bash $PWD/scripts/affordance/run_s3_2_predict_gpu.sh
bash scripts/server/submit_queue_job.sh 164 s3_2_eval 40000 1 "cards=0 1 2 3 5 6 7" -- bash $PWD/scripts/rc365/run_s3_2_eval_gpu.sh
#    one episode as a smoke test (different run name): ... -- env RUN=s3_2_smoke "OVERRIDES=episodes=1 tasks=[OpenDrawer]" bash $PWD/scripts/rc365/run_s3_2_eval_gpu.sh
# 4. (CPU) success, first event within 3 / 5 cm of the true and the given contact, failure classes overall and per task, AUROC; figures; run records
PYTHONPATH=$W/repos/starVLA_rc365:. /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_2_report.py --config configs/rc365/s3_2/closed_loop_pred.yaml
python scripts/rc365/s3_2_plot.py --refresh                                                  # figures of the weekly section (Mac or server)
python scripts/affordance/s3_2_run_record.py --commit <sha>
# watch one end-to-end episode in the simulator (CPU, renders a video; the learned map's contact in red on the left, the true contact in green on the right)
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/render_end_to_end_episode.py \
    --states $W/runs/affordance_module/s3_2_end_to_end_v1/closed_loop/s3_2_F_4000_pred_plan/states/OpenDrawer_A_true_000 --out OpenDrawer_000.mp4
```

Tests: `tests/affordance/test_s3_2_residual.py`, `tests/plan/test_rc365_map_plan.py`, `tests/analysis/test_s3_2_attribution.py`, and the simulator test of the frame conversion
`tests/rc365/test_s3_2_frames_sim.py` (RoboCasa365 environment; skipped without it).

Cost: about 0.97 GPU hours of wall time in all (heads 0.17, predict 0.02, smoke 0.03, closed loop 0.75; approved <= 2). Result: residual depth lifts the far30 3 cm hit 16.0 -> 17.3 % (far15 9.2 -> 13.6, lead30 8.2 -> 11.0)
and leaves the depth error at 4.9 cm; the confidence stays over-confident (ECE 0.25, temperature changes it by <= 0.011); from the image the closed loop succeeds in 17/80 episodes against 40/80 for the true plan
(paired -0.29 [-0.40, -0.19]); 66 of 80 episodes start from a contact more than 3 cm off the true one, and the confidence does not tell them apart (AUROC 0.60 [0.45, 0.76]).
`plan_eval_A` uses kitchens the policy has seen, the head's test set kitchens it has not: two different kinds of generalisation.

VLA Lead acceptance (2026-12-09, record section 7; outputs in `$W/runs/affordance_module/affo60_accept/`): the head decode re-run from `preds/` reproduces the
delivered rows exactly (far30 main 3 cm hit 17.25 % vs S2-1 16.02 % on the same 541 frames x 3 seeds); an independent recompute from `episodes.jsonl`
gives 17/80 vs 40/80, paired -0.287 [-0.400, -0.188] (episodes) / [-0.392, -0.188] (79 scenes), classes 66 / 3 / 3 / 8, AUROC 0.605; queue jobs about
0.97 GPU h, no closed loop overlapping another; the render command reproduced on `PickPlaceCounterToCabinet_A_true_000`. Only the record, figures, weekly
section and this section are in `main`; the code (derived from `agent/vla-engineer/affo-55`, carrying AFFO-20) stays on `agent/vla-engineer/affo-60` (`c44fd38`).

## 24b. R0 visual review package: the learned map in use, 80 episodes of S3-2 (AFFO-65, S3-V of AFFO-49; server CPU for the data, one GPU minute for the maps, Mac for the notebook)

The member's request (2026-12-09): see the learned map being used, step by step, for the 80 closed-loop episodes of S3-2 (AFFO-60): two views -> dense map -> decoded
candidates -> `interaction_record/v1` -> the 21-number plan -> FiLM F 4k -> gripper path -> result, with the review standard v1 (AFFO-49 comment) of 7 panels per episode.
Only new files (`affordance_vla/viz/r0_*.py`, the scripts below); nothing existing is changed. Selection rule (fixed before looking at results): A = the first 4 episodes of each task by seed order,
B = episodes where the map plan and the true plan disagree, at most 8 per task by seed order; 43 episodes are drawn. Output: `$W/runs/affordance_module/s3_v_review_v1/`
(`maps/` CPU, `maps_gpu/` GPU, `replay_v3/`, `bundle_v2/`, `logs/`; the first round's `replay/`, `replay_v2/` and `bundle/` stay). A map is drawn only for an episode whose recomputed decode matches
the saved plan within 1 mm (same candidates, same selected one, selected contact <= 1 mm); the others are marked in the table. Round 1 (CPU, 28 of 80 within 1 mm) drew no maps; round 2 (GPU, 80 of 80) draws them.

```bash
source envs/server/project_env.sh
# 1a. (CPU, about 4 s per episode, 8 threads) the dense map of every episode start again on the CPU, compared with plans/*.json (round 1: not within 1 mm, not used)
python scripts/affordance/r0_recompute_maps.py --device cpu --text cache model       # -> maps/cpu_bf16_text_{cache,model}/compare.json
# 1b. (GPU, shared queue, one card, about 1 minute) the same on the device and dtype of the S3-2 prediction; saves the raw dense output of every episode and compare.json
bash scripts/server/submit_queue_job.sh 164 r0_recompute 16000 1 "cards=0 1 2 3 5 6 7" -- bash $PWD/scripts/affordance/run_r0_recompute_gpu.sh --out runs/affordance_module/s3_v_review_v1/maps_gpu
# 2. (CPU, osmesa, one process per task, 8 in all, about 8 min) replay the states of episodes 0-2 of each task, map plan and true plan:
#    trajectories, 4 key frames (JPEG; "no contact: closest approach" written on the ones that are not the event they are named after), a side by side video (<= 20 s, 10 fps)
#    with the map's high-score cells drawn for the episodes whose map matches (--maps, default maps_gpu/cuda_bf16_text_model)
source envs/server/project_env.sh rc365
export PYTHONPATH=$PWD:$W/repos/starVLA_rc365:$PYTHONPATH
for T in CoffeeSetupMug OpenCabinet OpenDrawer PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceSinkToCounter TurnOffStove TurnOnSinkFaucet; do
  "$RC365_PYTHON" scripts/rc365/r0_replay_states.py --task $T --out runs/affordance_module/s3_v_review_v1/replay_v3 &
done; wait
# 3. (CPU, seconds) the data bundle for the notebook (about 20 MB); the maps of the drawn episodes that match within 1 mm go in
python scripts/report/r0_make_bundle.py --out $W/runs/affordance_module/s3_v_review_v1/bundle_v2 --replay $W/runs/affordance_module/s3_v_review_v1/replay_v3
# 4. (Mac, env affordance-vla-sim, about 1.5 min) copy bundle_v2/ to report/media/2026-12-09_affordance_R0_review/bundle/ and the key frames and videos of replay_v3/ (not the *_traj.npz, *_keys.json)
#    to .../replay/, then build and run the notebook (media 40 MB or less)
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_r0_review.py
```

Tests: `tests/viz/test_r0_select.py`, `tests/viz/test_r0_review.py`. Record: `docs/vla/2026-12-09_VLA_branch_affordance模块_S3-V_R0审核包.md`. Weekly section: `scripts/report/weekly_2026_12_07_affordance_r0_review.py`.
Cost: GPU about 0.016 h (one queue job, 59 s on one card; approved <= 0.1 h of what S3-2 left unused).

VLA Lead acceptance (2026-12-10, round 2 at `13a2911`; check outputs in `$W/runs/affordance_module/affo65_accept/`): the queue record shows one job, submitted
once, on one card (card 1, 59 s, about 0.016 GPU h); two episodes decoded again from `maps_gpu/cuda_bf16_text_model/*.npz` give the same candidates and the
same selected contact as `s3_2_end_to_end_v1/plans/*.json` (0.00 mm, `redecode.json`), and `compare.json` has 80 of 80 within 1 mm; media 35.4 MB (JPEG key
frames and pages); the notebook was rebuilt and run on the Mac from the bundle in 65 s, no window opened; pytest 858 passed and ruff clean on the branch;
on the NAS only new directories under `s3_v_review_v1/`. Checklist item 1 (the highest scores on the handle, mug handle or knob): not met. The top-score
cell is within 3 cm of the true contact in 7 of the 43 drawn episodes; the high-score area is a broad patch. This is a finding of the package, not a defect.
Only the notebook, its builder (`scripts/report/build_r0_review.py`, `scripts/report/r0_review_text.py`), the media, the record, the weekly section
`scripts/report/weekly_2026_12_07_affordance_r0_review.py` and this section are in `main`. The builder imports `affordance_vla/viz/r0_*.py`, which stays
with the other code and tests on `agent/vla-engineer/affo-65` (`13a2911`, carrying AFFO-20), so steps 1-4 are run from that branch.

## 25. Hard test set and base-policy drop gate: S4-0 (AFFO-62, of AFFO-49; server, GPU one job <= 3 h)

Platforms M = CoffeeSetupMug x grasp the handle, D = OpenDrawer x pull open; seven cells evaluated (nine defined in `configs/rc365/s4_0/conditions.yaml`), 60 paired
episodes per cell (a seed should give the same kitchen in every cell of a platform: true in D, not in 4-7 of 60 episodes per M cell, see the Result), the AFFO-16 base policy `steps_48000`, 12 simulator clients. Outputs (NAS only): `$W/runs/rc365_category/s4_0_v1/`
(`conditions/`, `feasibility/`, `eval/`, `run_record.json`). Doc: `docs/vla/2026-12-10_VLA_branch_类别泛化_S4-0_难测试集.md`.

```bash
# repository root of the A6000 server (main; the code came from agent/vla-engineer/affo-62)
source envs/server/robocasa365_env.sh; export W=/mnt/nas/xinyizheng/affordance_vla PYTHONPATH=$PWD
# 1. which handle models the OpenDrawer demonstrations show and which they never show (CPU, seconds)
"$RC365_PYTHON" scripts/rc365/s4_0_handles.py --out $W/runs/rc365_category/s4_0_v1/conditions
# 2. completability of every cell, two tests, <= 12 simulator processes (CPU, 30 demonstrations per cell)
"$RC365_PYTHON" scripts/rc365/s4_0_feasibility.py --conditions configs/rc365/s4_0/conditions.yaml --out $W/runs/rc365_category/s4_0_v1/feasibility --mode replay --procs 12
"$RC365_PYTHON" scripts/rc365/s4_0_feasibility.py --conditions configs/rc365/s4_0/conditions.yaml --out $W/runs/rc365_category/s4_0_v1/feasibility --mode goal --procs 12
# 3. the evaluation: ONE queue job (policy server on the card, 12 CPU simulator clients); restartable, finished episodes are skipped
#    check /home/xinyizheng/vid_tokenizer/queue/status.tsv first: no other closed-loop job of this project may run
bash scripts/server/submit_queue_job.sh 164 s4_0_eval 20000 1 "cards=0 1 2 3" -- env \
    CKPT=$W/runs/robocasa365_starvla/affo16_base_oft_lora_merged_48000/checkpoints/steps_48000_pytorch_model.pt \
    OUT=$W/runs/rc365_category/s4_0_v1/eval bash $PWD/scripts/rc365/run_s4_0_eval_gpu.sh      # about 2.8 h; a 12-episode trial: OVERRIDES="episodes=6 chunk=1"
# 4. run record (GPU hours from the queue's status.tsv, a plain-Python recount of the counts and paired differences)
"$RC365_PYTHON" scripts/rc365/s4_0_run_record.py --run $W/runs/rc365_category/s4_0_v1 --commit $(git rev-parse --short HEAD)
# 5. failure gallery and the review pages: notebook built and executed (project environment, CPU, about 10 min; media in report/media/s4_0_gallery/)
source envs/server/project_env.sh
python scripts/report/build_s4_0_gallery.py report/experiments/2026-12-10_s4_0_failure_gallery.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace report/experiments/2026-12-10_s4_0_failure_gallery.ipynb
# watch one episode: the same seed in two cells side by side with the gripper path (CPU, seconds, from the recorded videos)
python scripts/report/s4_0_watch_episode.py --eval $W/runs/rc365_category/s4_0_v1/eval --cells M_seen M_tall_thin --index 3 --out /tmp/M_seen_vs_tall_thin_03.mp4
```

Unit tests (no simulator): `tests/sim/test_rc365_variants.py` (variants off = the A / B / C evaluation of AFFO-16, unchanged), `tests/sim/test_rc365_feasibility.py`, `tests/sim/test_rc365_gallery.py`,
`tests/analysis/test_s4_0_*.py`. The variants wrap `affordance_vla/sim/rc365_eval.py` and do not edit it.

Result (60 paired episodes per cell, base `steps_48000`; details and the gate in the doc): `M_tall_thin` 17/60 against `M_seen` 34/60, drop +28.3 points [+15.0, +41.7] (gate met on M);
`D_heldout_handle` 33/60 against `D_seen` 41/60, drop +13.3 points [-1.7, +28.3] (gate not met on D); no training was started. GPU 2.90 h of 3
(trial 0.18 h, evaluation 2.72 h). Kitchen pairing (found after the run, `scripts/rc365/s4_0_kitchen_match.py`): in M, 5 / 7 / 4 episodes of tall_thin / short_wide / long_handle have another layout or style than M_seen for the same seed (D: none); on the same-kitchen episodes only, M_tall_thin is +29.1 points [+16.4, +41.8] (55 episodes), M_short_wide -5.7, M_long_handle +3.6; the gate verdict is unchanged. The completability rule (< 0.8 excluded) was applied to the goal-state check (1.00 in all 7 cells), not to the weaker open-loop replay (0.57-0.97).

VLA Lead acceptance (2026-12-10): recounted every cell from `eval/episodes.jsonl` (`$W/runs/rc365_category/s4_0_v1_lead_check/recount_r2_accept.json`; all
counts and paired drops match, the D_heldout_handle lower bound is 0.0 with another bootstrap seed), the feasibility counts from `feasibility/*.jsonl`, the
queue record (one card, 2.90 GPU h, no other closed-loop job at the same time) and the configuration (`clients: 12`); pytest 798 passed, ruff clean; the
notebook was rebuilt and executed on the server. The evaluation ran from uncommitted code at the branch point; every file it loads is unchanged since
`b9541cb`. Deviation accepted with a note: the completability rule was applied to the goal-state check instead of the open-loop replay (the replay
column is in the doc); `D_handle_large` (goal check 1.00) was left out for the GPU budget, not for completability. Gate: M met (`M_tall_thin`), D not
met; the project lead chose on AFFO-64 (2026-12-10) to run the stage-5 generalisation experiment on M only: cells `M_seen` and `M_tall_thin`, 60 paired
episodes each; `D_seen` as an auxiliary only. Code, record, notebook, media, weekly section `scripts/report/weekly_2026_12_07_category_test_set.py`
and this section are in `main`.

## 26. Category-level labels and paired counterfactuals (AFFO-63, S4-1 of AFFO-49; server, CPU only, no GPU)

Record: `docs/vla/2026-12-10_VLA_branch_类别泛化_S4-1_类别级标签和配对反事实.md`. Category labels for mug x grasp handle
(`category:mug_handle`) and drawer x pull open (`category:drawer_handle`), a transfer check on instances the model never saw, and category-level
paired counterfactuals (another grasp on the same handle; MimicGen-style object-centric retargeting, closed loop in the simulator, only
environment successes kept). Config: `configs/affordance/s4_1_category.yaml`. Code: `affordance_vla/affordance/category*.py`,
`affordance_vla/sim/rc365_category*.py`, `affordance_vla/sim/rc365_cf*.py`, `affordance_vla/viz/category*.py`, `scripts/affordance/s4_1_*.py`,
registry `configs/rc365/data_registry_s4_1/`. Outputs only in `$W/runs/rc365_category/s4_1_v1/` (`run_record.json` has commit, seeds, MimicGen
checkout). The demo and template sources are unchanged (`s4_1_check_unchanged.py`). Round 2 (same section): counterfactual type (a), another pretrain instance of the category in the same scene (`affordance_vla/sim/rc365_cf_swap.py`,
`affordance_vla/affordance/category_swap.py`, `scripts/affordance/s4_1_gen_swap.py`; S4-0 `rc365_variants.py` and `conditions.yaml` copied verbatim from `0c3cac9`),
and the category label of S4-0 scenes with no demonstration plus demonstration-free geometry numbers (`affordance_vla/affordance/category_geom.py`,
`affordance_vla/sim/rc365_category_scene.py`, `scripts/affordance/s4_1_s40_scenes.py`). New outputs: `s40_scenes/`, `counterfactual/lerobot_ab/`,
`counterfactual/stage5_root_ab/`; round 1's files are kept (`summary_round1.json`, `run_record_round1.json`). Round 3: the type (a) scenes keep the
demonstration's scene file and replace only the mug / handle bodies (`affordance_vla/sim/rc365_cf_xml.py`); switch `counterfactual.swap_carry_demo`
(default false; the label of X read like the label of Y, the hand keeps its demonstrated motion in the object's frame); control `scripts/affordance/s4_1_swap_selfcheck.py`
(the mug swapped for itself); `s4_1_s40_axis_fix.py`. Round 2's type (a) outputs are kept in `counterfactual/round2_swap/`.
Review pack (R1): `report/experiments/2026-12-10_s4_1_category_review.ipynb`,
weekly section `scripts/report/weekly_2026_12_07_category_labels.py`.

```bash
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD W=/mnt/nas/xinyizheng/affordance_vla
C=configs/affordance/s4_1_category.yaml
# 1. category models, transfer checks (mug, drawer, drawer leave-one-model-out, S4-0 shapes from a read-only S4-0 checkout)
"$RC365_PYTHON" scripts/affordance/s4_1_build_models.py --config $C
"$RC365_PYTHON" scripts/affordance/s4_1_transfer_check.py --config $C --platform mug
"$RC365_PYTHON" scripts/affordance/s4_1_transfer_check.py --config $C --platform drawer
"$RC365_PYTHON" scripts/affordance/s4_1_drawer_lomo.py --config $C
"$RC365_PYTHON" scripts/affordance/s4_1_variant_check.py --config $C --conditions <S4-0 checkout>/configs/rc365/s4_0/conditions.yaml --s4_0-commit b9541cb
# 2. per-demo labels (pretrain: all demos; target split: first 4 per instance), truth-record check, unchanged-source proof
"$RC365_PYTHON" scripts/affordance/s4_1_gen_labels.py --config $C
"$RC365_PYTHON" scripts/affordance/s4_1_gen_labels.py --config $C --split target --per-instance 4
"$RC365_PYTHON" scripts/affordance/s4_1_truth_check.py --config $C --n 10
"$RC365_PYTHON" scripts/affordance/s4_1_check_unchanged.py
# 3. counterfactuals (<= 10 CPU processes), exact-contact relabel, LeRobot bundles + stage5_root
"$RC365_PYTHON" scripts/affordance/s4_1_gen_counterfactual.py --config $C --set counterfactual.n_demos=40 --set counterfactual.workers=10
"$RC365_PYTHON" scripts/affordance/s4_1_relabel_counterfactual.py --config $C
"$RC365_PYTHON" scripts/affordance/s4_1_gen_counterfactual.py --config $C --summary
"$RC365_PYTHON" scripts/affordance/s4_1_gen_counterfactual.py --config $C --assemble
# 3b. round 2: S4-0 scene labels, type (a) (10 CPU processes, about 75 min), summary / bundles (new folders lerobot_ab, stage5_root_ab), replays
"$RC365_PYTHON" scripts/affordance/s4_1_s40_scenes.py --config $C
"$RC365_PYTHON" scripts/affordance/s4_1_gen_swap.py --config $C --set counterfactual.n_demos=40 --set counterfactual.workers=10
"$RC365_PYTHON" scripts/affordance/s4_1_gen_counterfactual.py --config $C --summary   # back up summary.json first (summary_round1.json)
"$RC365_PYTHON" scripts/affordance/s4_1_gen_counterfactual.py --config $C --assemble
"$RC365_PYTHON" scripts/affordance/s4_1_replay_counterfactual.py --config $C --sample cfa_OpenDrawer_0002_CabinetHandle029
# 3c. round 3: handle axis ratio of the S4-0 scenes, mug-for-itself control, type (a) regenerated (move round 2's type (a) outputs to counterfactual/round2_swap/ first, delete nothing)
"$RC365_PYTHON" scripts/affordance/s4_1_s40_axis_fix.py --config $C
"$RC365_PYTHON" scripts/affordance/s4_1_swap_selfcheck.py --config $C --set counterfactual.n_demos=40 --set counterfactual.workers=10 --set counterfactual.swap_carry_demo=true   # --decompose: scene-only / path-only
"$RC365_PYTHON" scripts/affordance/s4_1_gen_swap.py --config $C --set counterfactual.n_demos=40 --set counterfactual.workers=10 --set counterfactual.swap_carry_demo=true
"$RC365_PYTHON" scripts/affordance/s4_1_gen_counterfactual.py --config $C --summary   # back up summary.json first
"$RC365_PYTHON" scripts/affordance/s4_1_gen_counterfactual.py --config $C --assemble
"$RC365_PYTHON" scripts/affordance/s4_1_replay_counterfactual.py --config $C --sample cfa_CoffeeSetupMug_0020_mug_3_as_placed   # fails in a fresh process (1 of 223)
# 4. review pack (selection rule is in the doc, written before the results) and one replay; the notebook reads report/media/s4_1_category/
for S in select frames pages; do "$RC365_PYTHON" scripts/affordance/s4_1_review_figures.py --config $C --stage $S; done
"$RC365_PYTHON" scripts/affordance/s4_1_replay_counterfactual.py --config $C --sample cf_CoffeeSetupMug_0000_shift_m_+0.015
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_s4_1_category_review.py   # Mac or server env with nbformat
```

Cost: CPU only (software rendering), at most 12 parallel simulator processes; no GPU. Not a result: no policy was trained on the new
data (stage 5). Measured: mug transfer passes the AFFO-15 line on all 5 target mugs (merged landing 0.944, closing axis median 12.0 deg); the
drawer does not (merged landing 0.345, closing axis median 18.7 deg; same on pretrain leave-one-model-out); counterfactuals kept 104 / 320 (mug)
and 77 / 106 (drawer), all replayed deterministically (max state deviation 0.0). Round 2, "another instance of the same category" (type (a)):
kept 127 / 320 (mug) and 96 / 160 (drawer) in round 3, after the scene file of the swapped scenes was made the demonstration's own (round 2's 2 / 320 and 76 / 160 came from a rebuilt
scene file that differed from the demonstration's: mug 0.196 vs 0.0156 kg, fixtures moved; kept in `counterfactual/round2_swap/`, not a result); 222 of the 223 replay
successfully in a fresh process, 194 of 223 bit-exact (one mug sample fails: `cfa_CoffeeSetupMug_0020_mug_3_as_placed`). The mug swapped for itself: 34 / 40 for the
demonstration itself, 27 / 40 and 28 / 40 in the final configuration (below the 0.8 line; label-unchanged subset 17 / 20 and 15 / 19), 2 / 40 with round 2's code. S4-0 scenes, 64 drawer and 16 mug scenes, demonstration-free: the label's
motion is along the scene's slide joint in all drawer scenes (0.0 deg); CabinetHandle036 is a knob (no long axis, singular value ratio 1.01-1.04: the angle between the closing line and the
handle axis is undefined, null; the same holds for M short_wide, ratio 1.21-1.49), and one tall_thin scene has the label off the handle. No policy was trained.

VLA Lead acceptance (2026-12-10, after three rounds; outputs in `$W/runs/rc365_category/s4_1_v1_lead_accept/`):
- The mug transfer was recomputed independently with main's AFFO-18 code and matched. Five type-(b) samples, two round-2 type-(a) samples and three round-3 type-(a) samples (`r3_replay_*.json`: `mug_10` handle_aligned, `mug_17` as_placed, `CabinetHandle032`) were replayed offscreen in fresh processes. All succeeded at the recorded step with state deviation 0.0, and the fingers touched the swapped-in instance's meshes.
- The mug-for-itself control (34 / 40, 27 / 40, 28 / 40) and the type-(a) counts (mug 129 successes, 127 kept, 2 label errors; drawer 96 / 160) were recounted from the attempt records. Swapped-in instances come only from the pretrain split; the drawer pool excludes the S4-0 held-out and test handles.
- The M tall_thin cell was recomputed from the saved surfaces with main's `fit_frame` + `handle_mask` (on the handle 4 / 4, angles within 5 deg); the knob ratios match.
- The notebook was rebuilt on the Mac with 0 errors.
- Only the record, notebook, figures, report scripts, weekly section and this section are in `main`. The code stays on `agent/vla-engineer/affo-63` (`db0e4d2`) until AFFO-20.

## 27. Category generalisation, main experiment: four groups in the closed loop (AFFO-66, S5-1 of AFFO-49; server, GPU <= 10 h through the queue, one closed-loop job at a time)

Record: `docs/vla/2026-12-11_VLA_branch_类别泛化_S5-1_主实验.md` (no main conclusion; the R2 review pack waits for the member). Four groups, all FiLM route F, 8
tasks, 4000 of the 12000-step schedule: **C0** (no plan; AFFO-20's R0@4000, the same data as S2-2's F), **I-GT** (S2-2's F@4000, plan = the category map moved onto
the test instance), **K-GT** (category labels for M and D plus S4-1's counterfactual types a and b; same plan source as I-GT), **K-Pred** (K-GT's policy, the plan from
the map head retrained on category labels; motion, turn and kind come from the simulator). Test cells (S4-0's seeds, base seed 4000, 60 episodes each, `clients=12`):
`M_seen`, `M_tall_thin` (four groups), `D_seen` (C0 and K-GT). Config: `configs/rc365/s5_1/{data,K_GT,eval}.yaml`, `configs/affordance/s5_1_heads.yaml`, registry
`configs/rc365/data_registry_s5_1/`. Code: `scripts/rc365/s5_1_*.py`, `scripts/rc365/run_s5_1_*_gpu.sh`, `scripts/affordance/{s5_1_head_labels,s5_1_predict_plans}.py`,
`affordance_vla/analysis/s5_1_{stats,keyframes}.py` (pre-registered stats, commit `56c5c8d`, before the first evaluation job), `affordance_vla/sim/rc365_plan_feed_cat.py`,
`affordance_vla/viz/r2_*.py`, `scripts/report/{r2_make_bundle,build_r2_review,r2_review_text}.py`. Outputs only in `$W/runs/rc365_category/s5_1_v1/` (`run_record.json`
has the commit, seeds, checkpoints, data composition, every queue job with its GPU hours from `status.tsv`, and the pre-registration time against the first evaluation job).
K-Pred needs a one-card queue job for the head (0.37 h) and one for the map -> record step (0.02 h). Nothing of AFFO-20 / S2-2 / S3-2 / S4-0 / S4-1 is changed; a new
run uses a new folder.

```bash
# 0. data (CPU): category-level plan tables, bundles without the excluded sample, stage-5 data root, composition table and checks
cd ~/wt-affo-66; source envs/server/project_env.sh; export PYTHONPATH=$PWD
python scripts/rc365/s5_1_build_data.py --config configs/rc365/s5_1/data.yaml --stage tables bundles check
python scripts/rc365/s5_1_compare_configs.py            # C0 / K-GT differ from S2-2's F only in the listed keys -> config_compare/
# 1. K-GT training, one card (2.2 h), then fold the adapters of C0 (R0@4000) and K-GT into the weights (CPU)
bash scripts/server/submit_queue_job.sh 164 s5_1_train_K_GT 40000 1 "cards=0 1 2 3 5" -- bash $PWD/scripts/rc365/run_s5_1_train_gpu.sh
bash scripts/rc365/s5_1_merge.sh
# 2. K-Pred's map head: labels (links), cache, sensor depth, features + 3 seeds (queue), head tables, test frames, maps -> records (queue)
python scripts/affordance/s5_1_head_labels.py --out $W/runs/rc365_category/s5_1_v1/head/labels
python scripts/affordance/s2_1_build_cache.py --config configs/affordance/s5_1_heads.yaml
python scripts/affordance/s3_2_sensor_depth.py --config configs/affordance/s5_1_heads.yaml
bash scripts/server/submit_queue_job.sh 164 s5_1_head_train 16000 1 "cards=0 1 2 3 5 6 7" -- bash $PWD/scripts/affordance/run_s5_1_head_train_gpu.sh
python scripts/affordance/s2_1_eval.py --config configs/affordance/s5_1_heads.yaml
source envs/server/robocasa365_env.sh
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s5_1_render_frames.py --cells M_seen M_tall_thin
bash scripts/server/submit_queue_job.sh 164 s5_1_predict 16000 1 "cards=1 2 3" -- bash $PWD/scripts/affordance/run_s5_1_predict_gpu.sh
# 3. evaluation: ONE closed-loop job at a time (look at /home/xinyizheng/vid_tokenizer/queue/status.tsv first); restartable; <= 12 simulator processes
for G in C0 I-GT K-GT K-Pred; do   # submit the next one after the previous has left the queue: scripts/rc365/s5_1_submit_after.sh <previous job file> <group>
  bash scripts/server/submit_queue_job.sh 164 s5_1_eval_${G//-/_} 24000 1 "cards=2 3 5 6 7" -- env GROUP=$G bash $PWD/scripts/rc365/run_s5_1_eval_gpu.sh
done
# 4. numbers (standard library only, no GPU, no simulator): eval/summary.json and eval/table.md
python scripts/rc365/s5_1_report.py --eval $W/runs/rc365_category/s5_1_v1/eval
python scripts/rc365/s5_1_run_record.py --commit <sha> --prereg-commit 56c5c8d
# 5. watch one episode, the four groups side by side (CPU, offscreen, software rendering; the evaluation recorded the states)
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s5_1_replay_groups.py --cell M_tall_thin --index 0 --out $W/runs/rc365_category/s5_1_v1/eval/M_tall_thin_000.mp4
# 6. R2 review pack: bundle on the server (CPU), notebook on the Mac (from the bundle, summary.json and the videos in report/media/2026-12-11_affordance_R2_review/)
python scripts/report/r2_make_bundle.py --eval $W/runs/rc365_category/s5_1_v1/eval --out $W/runs/rc365_category/s5_1_v1/r2_bundle
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_r2_review.py --date 2026-12-11 --commit <sha>
```

Weekly section `scripts/report/weekly_2026_12_07_category_main.py` (media `report/media/weekly_2026_12_07/category_main/`).

Cost: 8.00 GPU hours of the 10 h cap (queue `status.tsv`; the runs that count 7.18 h, the other 0.83 h is the aborted K-GT run with the frame bug 0.53 h, a stopped start 0.10 h and two
trials 0.20 h; the K-Pred evaluation is split into two jobs after one chunk crashed in the renderer). Not a result: the pass lines were not met (`M_tall_thin` K-GT - C0
+1.7 points [-6.7, +10.0]; K-GT - I-GT -3.3 [-10.0, +3.3]; retained gain -3.00 [-6.0, +1.0]); one seed, 60 episodes per cell; K-GT - C0 contains the plan and the extra
counterfactual episodes at once. Before / after check of the shared code touched (`scripts/affordance/s2_1_build_cache.py`, `rc365_plan_feed*.py`, `rc365_plan_hooks.py`):
the S2-1 cache code gives identical output on 120 of 120 frames (`$W/runs/rc365_category/s5_1_v1/before_after_check.log`); the other three get hooks whose defaults are the old behaviour
(full test suite: 999 passed).

Only the record, the notebook, its builder (`scripts/report/build_r2_review.py`, `scripts/report/r2_review_text.py`), the media, the weekly section and this
section are in `main`. The builder imports `affordance_vla/viz/r2_*.py` and `affordance_vla/analysis/s5_1_stats.py`, which stay with the other code and tests on
`agent/vla-engineer/affo-66` (`9524c49`, carrying AFFO-20, AFFO-59, AFFO-63 and AFFO-65), so steps 0-6 are run from that branch.

VLA Lead acceptance (2026-12-11, round 1, `9524c49`): passed. Recomputed with a separate plain-Python script from the four `episodes.jsonl`
(`$W/runs/rc365_category/affo66_accept/recompute66.py` -> `recompute66.json`; the pre-registered bootstrap seed 20261210 and a second seed 7). Successes of 60
(`M_seen` / `M_tall_thin` / `D_seen`): C0 22 / 6 / 38, I-GT 13 / 9 / -, K-GT 18 / 7 / 22, K-Pred 7 / 3 / -. Every paired difference, interval, gap, the retained gain
(-3.00 [-6.0, +1.0]), the error medians, the attribution and the K-Pred picks equal `eval/summary.json` (226 values, 0 differences); the three pass lines are not met.
The second seed moves two interval ends by one episode and no conclusion. Queue `status.tsv`: 12 jobs, 8.00 GPU h <= 10 h, one card each; the four closed-loop
evaluations ran one after another on card 2 (01:14-09:04) with no other closed-loop job in that window; `clients=12` in all four. Pre-registration `56c5c8d`
(00:55:14) precedes the first formal evaluation (C0, 01:14); the voided trial I-GT job was written at 00:55:57; `s5_1_stats.py` is unchanged after `56c5c8d`. Data: the
recorded configs differ from S2-2's F only in the listed keys; `cfa_CoffeeSetupMug_0020_mug_3_as_placed` (index 179 of 231 in code-point order) is not in training;
no training episode carries an object scale; 2 of the 60 tall-thin (layout, style, instance) triples occur in training, as designed (seen mug, seen kitchen, new
scale). Code, in a server worktree at `9524c49`: pytest 998 passed, 3 skipped with `tests/affordance/test_category_cf_mimicgen.py` left out (the delivery reports
999); ruff clean; no file over 500 lines; the S2-1 cache before / after check is 120 of 120 identical. Step 5 with `--cell M_tall_thin --index 11` runs on the
server and its labels match the records (C0 fail, I-GT success, K-GT success, K-Pred fail). Corrections to the record: (1) all four groups start from the same base
`steps_48000` and add 4000 steps of a new 12000-step schedule (200 warm-up steps, cosine, lr 5e-5), so C0 below S4-0's base is not "4000 against 48000 steps";
inference: the further fine-tuning itself costs success, and every comparison is 4000 against 4000 steps; (2) on `M_tall_thin` K-GT's first contact is within
5 cm of the true contact in 56 of 60 episodes (C0 36), yet 49 of them fail after contact; inference: the limit lies after contact, which the plan does not cover;
(3) R2 checklist item 13 prints fractions labelled as points (0.0167 = +1.7 points) and items 3-4 print raw dicts; the correct numbers are in AFFO-67's
description. Not checked: why `plans_kgt` has 102 mug rows against 105 human episodes; the K-Pred head was trained from a tree marked `aa785b4+dirty`.

## 28. Route B: category 3D map registration from depth, and the offline benchmark shared with route A (AFFO-71, S5-2 of AFFO-49; server CPU, 0.017 GPU h)

> On `main` this section has only the record, the review notebook, its builder and media, and the commands (VLA Lead, 2026-12-10, after acceptance).
> The code is on branch `agent/vla-engineer/affo-71` (`0aceb1b`; it merges `affo-63` and `affo-60`, so it carries AFFO-20) and comes to `main` with AFFO-20.
> Section 27 is reserved for AFFO-66 (S5-1), section 29 for AFFO-72 (S5-3, route A), section 30 for AFFO-73 (S5-4).

Record: `docs/vla/2026-12-10_VLA_branch_类别泛化_S5-2_类别map配准.md`. Offline benchmark: 60 frames per cell (`M_seen`, `M_tall_thin`, auxiliary `D_seen`), the first frame after an S4-0 seed reset,
with RGB, depth, K, T, segmentation, truth record and a manifest with SHA-256 per file; a pure numpy scoring script (three classes hit <= 3 cm / offset 3-10 cm / wrong > 10 cm, closing and approach angles,
paired differences with a 10000-draw fixed-seed bootstrap); references: the S3-2 residual-depth head (one queue job) and the round trip of the truth map (CPU). Route B (`pred:category_reg`):
lift two depth maps, remove the counter, cluster, fit the mug body (RANSAC circle) and the handle azimuth, paste the S4-1 category map on the observed points, read the handle-region peak;
tiers B-geo (main; inputs only), B-oracle (segmentation gives the target points), B-vlm (not run). Config: `configs/affordance/s5_bench.yaml`, `s5_score.yaml` (registered with the scoring code before the first M_tall_thin score), `s5_register.yaml`.
Code: `affordance_vla/affordance/s5_*.py`, `category_register*.py`, `affordance_vla/sim/s5_bench_frames.py`, `affordance_vla/viz/s5_*.py`, `scripts/affordance/s5_*.py`, `scripts/rc365/s5_bench_export.py`, `scripts/report/build_s5_2_category_reg.py`.
Outputs only in `$W/runs/rc365_category/s5_bench_v1/` and `$W/runs/rc365_category/s5_2_reg_v1/` (`run_record.json`: commits, manifest hash, parameters, GPU use). Review pack: `report/experiments/2026-12-10_s5_2_category_reg.ipynb`, media `report/media/s5_2_category_reg/` (9 MB).

```bash
source envs/server/project_env.sh; export PYTHONPATH=$PWD W=/mnt/nas/xinyizheng/affordance_vla
R=$W/runs/rc365_category/s5_bench_v1; O=$W/runs/rc365_category/s5_2_reg_v1
# 1. benchmark frames (simulator, CPU; <= 8 processes), truth files and manifest, check
python scripts/rc365/s5_bench_export.py --help    # shards: --shard k/n, --range, --subdir (frames / frames_dev), --cells
python scripts/affordance/s5_bench_manifest.py && python scripts/affordance/s5_bench_manifest.py --verify
# 2. route B and the round trip (CPU), the blind check (inputs only -> byte-identical predictions)
python scripts/affordance/s5_2_register.py --mode b_geo    --root $R --frames frames --out $O/preds/b_geo
python scripts/affordance/s5_2_register.py --mode b_oracle --root $R --frames frames --out $O/preds/b_oracle
python scripts/affordance/s5_bench_roundtrip.py --root $R --frames frames --out $O/preds/roundtrip
python scripts/affordance/s5_check_blind.py --root $R --frames frames > $O/blind_check.txt
# 3. S3-2 head on the 180 frames (GPU, queue, one card, about one minute)
bash scripts/server/submit_queue_job.sh 164 s5_2_s32_head 16000 1 "cards=2 3 5 6 7" -- \
    bash $PWD/scripts/affordance/run_s5_bench_s32_head_gpu.sh --root $R --out $O/preds/s32
# 4. scores (pure Python on the prediction files), run record, review pack
python scripts/affordance/s5_bench_score.py --root $R --cells M_seen M_tall_thin --reference s32 --out $O/scores \
    --method s32=$O/preds/s32 --method b_geo=$O/preds/b_geo --method b_oracle=$O/preds/b_oracle --method roundtrip=$O/preds/roundtrip
python scripts/affordance/s5_bench_score.py --root $R --cells D_seen --reference s32 --out $O/scores_d_seen --method s32=$O/preds/s32 --method roundtrip=$O/preds/roundtrip
python scripts/affordance/s5_2_run_record.py --run $O --bench $R --registration-commit 569fe9b
python scripts/affordance/s5_2_figures.py --run $O --bench $R --media report/media/s5_2_category_reg
python scripts/report/build_s5_2_category_reg.py
```

Measured (60 frames per cell; 3 cm hit rate / wrong target > 10 cm or no answer): `M_tall_thin` B-geo 41/60 (68.3 %) / 2/60 (3.3 %) -> passes the line (>= 50 % and <= 10 %);
B-oracle 44/60 / 1/60; S3-2 head 0/60 / 35/60; truth-map round trip 60/60 / 0/60. `M_seen`: B-geo 44/60 / 1/60; B-oracle 42/60; S3-2 head 1/60 / 31/60; round trip 59/60. Paired difference B-geo minus S3-2 head in hit rate:
+68.3 points [+56.7, +80.0] (`M_tall_thin`), +71.7 [+60.0, +83.3] (`M_seen`). B-geo reads the two depth maps only (blind check: 120 frames, 0 differ). Of the 35 B-geo frames that are not hits, 32 are a
registered body with the handle-region peak 3-10 cm off the true contact; the other 3 have no answer (`handle_not_visible` 1 + 1, `no_target` 1 in `M_tall_thin`; counted as wrong target). The `s5_score.yaml` of `aa026a8` had an unquoted colon (YAML error), fixed in `569fe9b` with a test; no threshold changed.
GPU: one queue job (card 2), 0.017 h of the 0.2 h budget. Not run: B-vlm. Not a result: development-frame numbers (indices 60-99) used to set the parameters.

VLA Lead acceptance (2026-12-10, round 1 at `0aceb1b`; outputs in `$W/runs/rc365_category/affo71_accept/`): an independent plain-Python recompute from the
prediction and truth files (`recompute71.py`, its own bootstrap seed) matches every count, rate, median and interval above (B-geo on `M_tall_thin` 41 / 17 / 2,
+68.3 points [+56.7, +80.0] over the S3-2 head). Median angles of B-geo on `M_tall_thin`: closing line 9.6 deg, approach 10.1 deg (S3-2 head 69.2 / 40.2).
The benchmark `aa026a8` was pushed on its own and its manifest hashes verify; B-geo reads only the depth maps, K and T (code read; blind check 120 / 120 identical).
Registration `569fe9b` at 17:05:59 UTC; the first benchmark prediction at about 17:08 UTC and the first score at 17:12 UTC (NAS clock corrected by -5.5 min); no
route-B output on benchmark frames exists before it (`s5_2_dev` uses indices 60-99). GPU: one job `164_s5_2_s32_head`, card 2, 17:11-17:12 UTC, after AFFO-70 was
approved (16:27 UTC). pytest 944 passed / 3 skipped, ruff clean, largest new file 429 lines; besides `EXPERIMENTS.md` and the README only new files. The S3-2 head
also hit 0 / 10 on CoffeeSetupMug in its own closed loop (median 8.4 cm), so its 0 / 60 here is the head, not the benchmark; it was trained on per-demonstration
labels, and the like-for-like 2D control (AFFO-66's category-label head) is added in S5-4.
The 32 B-geo offsets (3.1-5.8 cm; `offset_geom71.json`) differ by cell. On `M_seen` the reading is at the right azimuth (5 deg) but low: the truth is at 0.72 of the
body height and B-geo reads at 0.27. On `M_tall_thin` it is about 50 deg around the body from the truth (3.3 cm sideways) and somewhat high (0.38 of the body height, truth 0.26). Whether those tall-thin truth points still lie
on the handle has not been checked; this bears on the benchmark truth and is to be looked at in the AFFO-72 acceptance.
Correction (VLA Lead, 2026-12-15): 15 of the 120 mug truth points (`M_tall_thin` 12, `M_seen` 3) lie on the cup body, not on the handle. Against the repaired truth
`benchmark_truth_v2` B-geo is `M_tall_thin` 52 / 6 / 2 (86.7 %) and `M_seen` 47 / 12 / 1; see section 32. The numbers above are against the old truth and stay as they were.

## 29. Route A: affordance map head on the point cloud, scored on the S5 offline benchmark (AFFO-72, S5-3 of AFFO-49; server, CPU for frames and cache, GPU 1.72 h in 11 queue jobs, 2.1 h approved)

Branch `agent/vla-engineer/affo-72`, from the benchmark commit `aa026a8`. Record: `docs/vla/2026-12-11_VLA_branch_类别泛化_S5-3_点云affordance头.md`. Registration (pass line, main model, ablations, comparisons, review rule): `configs/affordance/s5_3_register.yaml`, committed (`39f5b70`) before the first scoring. Everything new is in new files; `configs/affordance/s5_score.yaml` is AFFO-71's file (quoting fix only).

```bash
cd ~/wt-affo-72 && source envs/server/robocasa365_env.sh && export W=/mnt/nas/xinyizheng/affordance_vla PYTHONPATH=$PWD:$PWD/scripts/affordance
AV=/data/xinyizheng/envs/affordance-vla/bin/python; C=configs/affordance/s5_3_point.yaml; R=$W/runs/rc365_category/s5_3_point_v1
# 1. frames of 842 training demonstrations (CPU software rendering, 8 processes, about 1 h) and the benchmark scenes (isolation check input)
"$RC365_PYTHON" scripts/affordance/s5_3_render_frames.py --config $C
"$RC365_PYTHON" scripts/rc365/s5_3_bench_scenes.py
# 2. isolation check (writes check/split_check.json and check/excluded_demos.json), point-set cache (CPU, 10 workers)
$AV scripts/affordance/s5_3_check_split.py --config $C
$AV scripts/affordance/s5_3_build_cache.py --config $C --workers 10
# 3. GPU, shared queue only (one card each; features about 5 min, main about 19 min, no_vlm 18 min, frames_654 9 min, predict 2 min each)
S=scripts/server/submit_queue_job.sh; G=$PWD/scripts/affordance/run_s5_3_gpu.sh
bash $S 164 s5_3_features 16000 1 "cards=1 2 3 5 6 7" -- bash $G features
for V in main no_vlm frames_654; do bash $S 164 s5_3_train_$V 16000 1 "cards=1 2 3 5 6 7" -- bash $G train --variants $V; done
for V in main no_vlm frames_654; do bash $S 164 s5_3_predict_$V 16000 1 "cards=1 2 3 5 6 7" -- bash $G predict --variant $V; done
# 4. score (S3-2 head and the round-trip ceiling are AFFO-71's prediction folders), recompute in plain Python, run record
P2=$W/runs/rc365_category/s5_2_reg_v1/preds; B=$W/runs/rc365_category/s5_bench_v1
M="--method s32=$P2/s32 --method roundtrip=$P2/roundtrip --method pointmap_main=$R/preds/pointmap_main --method pointmap_no_vlm=$R/preds/pointmap_no_vlm --method pointmap_frames_654=$R/preds/pointmap_frames_654"
$AV scripts/affordance/s5_bench_score.py --root $B $M --reference s32 --out $R/scores
$AV scripts/affordance/s5_3_recompute.py --root $B --scores $R/scores --out $R/scores --reference s32 $M   # exit 1 if a number differs
$AV scripts/affordance/s5_3_run_record.py --scores $R/scores
# 5. blind-prediction test, review pack (JPEGs into report/media/s5_3_point_head/), notebook (Mac or server env with nbformat)
$AV -m pytest tests/affordance/test_point_blind.py tests/affordance/test_point_pages.py tests/affordance/test_point_head.py -q
$AV scripts/affordance/s5_3_review_figures.py --run $R --bench $B --scores $R/scores --main pointmap_main --reference s32 --ref-preds $P2/s32 --media report/media/s5_3_point_head
cp $R/scores/{scores,failure_types,recompute}.json report/media/s5_3_point_head/
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_s5_3_point_head.py
```

Measured (benchmark `aa026a8`, 60 frames per cell, one training seed per variant; hit <= 3 cm / offset 3-10 cm / wrong > 10 cm, no record counts as wrong): main model on `M_tall_thin` 5 / 7 / 48 (8.3 % hit, 80.0 % wrong), S3-2 head 0 / 25 / 35, round-trip ceiling 60 / 0 / 0. **Pass line (hit >= 50 %, wrong <= 10 %) not met by the main model, nor by either ablation** (`no_vlm` 9 / 11 / 40, `frames_654` 14 / 21 / 25 with 21 frames without a record). Paired difference main minus S3-2 on `M_tall_thin`: hit +8.3 points (95 % interval 1.7 to 16.7), wrong target +21.7 (5.0 to 38.3). `M_seen`: main 2 / 4 / 54; `D_seen`: main 15 / 20 / 25, S3-2 10 / 32 / 18. For the main model on `M_tall_thin`, 46 of 60 frames have no candidate within 10 cm of the truth (the score map has no peak on the mug), 1 frame has a candidate within 3 cm that is not selected. Isolation: the benchmark scale (0.8, 0.8, 1.3) is not in the training data; 1 demonstration with the same kitchen and mug instance as a benchmark scene is excluded; the 12 pretrain mugs are shared with training and 2 benchmark kitchens appear in training (reported, not removed). GPU: 1.72 h by `status.tsv` against 1.5 h registered; 2.1 h approved after two training jobs (23 min each) were stopped by a batch-assembly bug (fixed in `db60269`). Not a result: no policy was run; panels F, G and the video do not exist offline. The notebook was rebuilt on the Mac with 0 errors.

On `main`: only the record, notebook, figures, report script, README entry and this section. The code (point head, frames, cache, scoring wrappers, tests) stays on `agent/vla-engineer/affo-72` (`62a7c59`) until AFFO-20.

VLA Lead acceptance (2026-12-11, round 1 at `62a7c59`; outputs in `$W/runs/rc365_category/affo72_accept/`): the delivery passes; route A does not pass the offline line.
An independent plain-Python recount from the prediction and truth files (`recount72.py`, its own bootstrap seed) gives the same hit / offset / wrong counts for every
method in every cell: `M_tall_thin` main 5 / 7 / 48 (2 without a record), `no_vlm` 9 / 11 / 40 (3), `frames_654` 14 / 21 / 25 (21), S3-2 head 0 / 25 / 35;
`M_seen` main 2 / 4 / 54, `no_vlm` 13 / 10 / 37, `frames_654` 17 / 13 / 30, S3-2 head 1 / 28 / 31; `D_seen` main 15 / 20 / 25, `no_vlm` 4 / 22 / 34, `frames_654` 3 / 7 / 50,
S3-2 head 10 / 32 / 18. Paired hit-rate difference against the S3-2 head on `M_tall_thin`: main +8.3 points [+1.7, +15.0] (the delivery's upper end 16.7 is one frame
away; different bootstrap seed), `no_vlm` +15.0 [+6.7, +25.0], `frames_654` +23.3 [+13.3, +35.0]; route B (B-geo, §28) is at 41 / 17 / 2 on the same frames. The
delivery's own recompute matches `scores.json` to 1.1e-14. The manifest verifies at `aa026a8` (180 frames, no problems). Registration `39f5b70` (02:05 UTC+8 on
12-11) precedes the first benchmark prediction (19:48) and the first score file (19:57, server time UTC+8). GPU: 11 queue jobs, one card each, 103 min = 1.72 h,
all after AFFO-70 was approved (00:27 UTC+8); the `main` retraining took 19 min. pytest 950 passed / 3 skipped, ruff clean, largest changed file 338 lines; no
existing S3-2 or evaluation-wrapper file changed. Ablations (epochs differ: 10 / 8 / 40, so they are not clean): on the mugs the head without VLM features does
better than with them (`M_tall_thin` hit 9 vs 5, `M_seen` 13 vs 2), on the drawer worse (4 vs 15); `frames_654` has the most mug hits but leaves 20-21 frames per
mug cell without a record and is the worst on the drawer. The failure is the score map, not the decoder: in 46 of 60 `M_tall_thin` frames no candidate is within
10 cm of the truth (peaks on the counter edge or the robot base). Disclosed deviations: 16384 points per cloud (8192 left almost no positive points at 2 cm voxels),
`frames_654` is 728 main frames, parallel training jobs overwrote `train_record.json` (the run record was rebuilt from the per-head histories and queue times).
Isolation is by scale, as the benchmark defines it; the instances are seen. Any leak could only raise route A, which fails by a wide margin. Still not checked:
whether the tall-thin truth points about 50 deg around the body (§28) lie on the handle; S5-4's closed-loop success does not depend on them.

## 30. Route B in the closed loop: K-Pred-Reg (AFFO-73, S5-4 of AFFO-49; server, GPU 1.033 h through the queue, one closed-loop job at a time)

Record: `docs/vla/2026-12-14_VLA_branch_类别泛化_S5-4_新map头闭环.md` (no main conclusion; waits for R2 and approval 6). One new group, **K-Pred-Reg**: AFFO-66's K-GT policy
(`s5_1_K_GT_merged_4000`, not retrained), the plan from route B (AFFO-71's B-geo, `pred:category_reg`) read once at the episode start; `kind`, `motion`, `turn` and the plan
end from the simulator exactly as K-Pred. C0, I-GT, K-GT, K-Pred are AFFO-66's `episodes.jsonl` (not rerun), paired by seed. Cells `M_seen`, `M_tall_thin`, 60 episodes each
(base seed 4000), `clients=12`. K-Pred-PC (AFFO-72) and route A are not run. Config: `configs/rc365/s5_4/eval.yaml` (extends `../s5_1/eval.yaml`; the resolved S5-1
config is pinned by sha256 in a test). Code: `affordance_vla/affordance/s5_4_plans.py`, `scripts/affordance/s5_4_predict_plans.py` (`--record-source {head_2d (default,
S5-1's path unchanged), category_reg}`), `scripts/rc365/{run_s5_4_eval_gpu.sh,s5_4_report.py,s5_4_recompute.py,s5_4_handle_check.py,s5_4_run_record.py}`,
`affordance_vla/analysis/s5_4_stats.py` (AFFO-66's pre-registered rules applied to the new group; pre-registration commit `52ae6d2`, 2026-12-11 20:48:30 local, before the
first job at 20:49), `affordance_vla/viz/s5_4_*.py`, `scripts/report/{s5_4_make_bundle,build_s5_4_review,s5_4_review_text}.py`. `scripts/rc365/s5_1_client.py`,
`s5_1_replay_groups.py` and `affordance_vla/viz/r2_{panels,data,page}.py` only gained the new group name (defaults unchanged). Outputs only in
`$W/runs/rc365_category/s5_4_v1/` (`run_record.json`: commits, pre-registration time against the first job, queue jobs with GPU hours from `status.tsv`).

```bash
# repo root on the server; W=/mnt/nas/xinyizheng/affordance_vla
python scripts/affordance/s5_4_predict_plans.py --record-source category_reg        # CPU, seconds: 120 plan files + record_source.json
# GPU, queue only (look at /home/xinyizheng/vid_tokenizer/queue/status.tsv first):
bash scripts/server/submit_queue_job.sh 164 s5_4_eval_K-Pred-Reg 40000 1 "cards=0 1 2 3" -- \
    env GROUP=K-Pred-Reg bash $PWD/scripts/rc365/run_s5_4_eval_gpu.sh
python scripts/rc365/s5_4_report.py             # eval/summary.json + table.md (CPU, standard library)
python scripts/rc365/s5_4_recompute.py          # independent plain-Python recompute, compares with summary.json
python scripts/rc365/s5_4_handle_check.py       # is the true contact on the handle where route B reads ~50 deg away round the body
python scripts/report/s5_4_make_bundle.py --out $W/runs/rc365_category/s5_4_v1/r2_bundle_v11
python scripts/rc365/s5_4_run_record.py --commit <sha> --prereg-commit 52ae6d2
# replay video of one episode (CPU): scripts/rc365/s5_1_replay_groups.py --eval $W/runs/rc365_category/s5_4_v1/eval_view --cell M_tall_thin --index 11 \
#     --groups K-GT K-Pred K-Pred-Reg C0 --out $W/runs/rc365_category/s5_4_v1/videos/M_tall_thin_011.mp4
# Mac, env affordance-vla-sim: python scripts/report/build_s5_4_review.py --commit <sha> --d-note "<one sentence>"   # report/experiments/2026-12-14_s5_4_kpred_routes.ipynb
```

Result (60 paired episodes per cell; successes `M_seen` / `M_tall_thin`): C0 22 / 6, I-GT 13 / 9, K-GT 18 / 7, K-Pred (2D head) 7 / 3, **K-Pred-Reg 18 / 9**. `M_tall_thin`
paired differences: K-Pred-Reg - C0 +5.0 [-5.0, +15.0], - K-GT +3.3 [-5.0, +13.3], - K-Pred +10.0 [+1.7, +20.0]; K-GT - C0 +1.7 [-6.7, +10.0]. Retained gain
(K-Pred-x - C0) / (K-GT - C0) on `M_tall_thin`: 2D head -3.00 [-6.0, +1.0], route B 3.00 [-0.5, 7.0] (line >= 0.5); the denominator is +1.7 points and positive in only 57 % of the
resamples, so the ratio carries no statistical weight; on `M_seen` K-GT - C0 = -6.7 and the ratio is undefined for both. Pick at the start (hit / off / wrong / none): route B
`M_seen` 44 / 15 / 0 / 1, `M_tall_thin` 41 / 17 / 0 / 2 (2D head 4 / 23 / 33 / 0 on both). Record contact median 1.2 / 2.0 cm (2D head 41.1 / 12.5); approach direction median
94.1 / 51.9 deg (3 % within 20 deg), closing line 17.3 / 23.4 deg. Attribution on `M_tall_thin` (record wrong / not followed / followed, failed / success): K-Pred-Reg 19 / 4 / 31 / 6.
Wiring check: all 120 episode-start frames have the pixel hash of S5-2's benchmark frames; B-geo on them equals `s5_2_reg_v1/preds/b_geo` (max point difference 0). The independent recompute
matches 82 of 82 values. `frame_match` mismatches 0. GPU 1.033 h of 2.5 h (trial 0.183 h + `K-Pred-Reg` 0.85 h, card 1). True contact on the handle? On `M_tall_thin`, of the 17
route-B reads 3-10 cm off, 12 are 41-62 deg round the body from the true contact; there the true contact lies 0.1-0.5 cm outside the fitted body circle and 1.9-3.2 cm from the
nearest handle point (not on the handle; route B's read is), in the 41 hits it lies 1.2 cm outside the circle (median) and 0.3 cm from a handle point. Not done: K-Pred-PC, route A,
`D_seen`, a byte-level before/after comparison of the AFFO-66 pages.

On `main`: only the record, notebook, figures and review bundle (`report/media/s5_4_kpred_routes/`, 33.2 MB), the notebook builder and its text module, the README entry, this
section and weekly section 12. The code stays on `agent/vla-engineer/affo-73` (`be2c8a2`) until AFFO-20; the builder imports `affordance_vla/viz/s5_4_*` and `r2_*` from that branch.

VLA Lead acceptance (2026-12-14, round 1 at `be2c8a2`; outputs in `$W/runs/rc365_category/affo73_accept/`): passed. An independent plain-Python recompute from the five
`episodes.jsonl` (`recompute73.py`, adapted from the AFFO-66 acceptance script, with the pre-registered and a second bootstrap seed) gives the same success counts, paired
differences and intervals, retained gains, start picks and attribution as above; the seed of every (cell, index) is the same in all five groups. Queue: two jobs on card 1,
trial 20:49-21:00 and `K-Pred-Reg` 21:01-21:52 (12-11, server time UTC+8), 1.03 GPU-h of 2.5; the pre-registration commit `52ae6d2` (20:48:30) precedes the trial by under a
minute. The two merge commits (20:39) came two minutes before the merge-plan comment (20:41); no other work came before it. Shared evaluation code: `s5_1_client.py` and
`s5_1_replay_groups.py` only add the group name to the existing dispatch (diff read), so the existing groups' paths are unchanged; no byte-level comparison of pages was made.
pytest 1037 passed / 2 skipped on the server, ruff clean, largest source file 495 lines. Figures: I opened `summary.png`, the four story figures and `handle.jpg`; every panel
renders and reads at full width. The main-text example (index 11) is from the rule-selected set but was picked after the results, as the record says; it shows the four
outcomes, not the typical episode. Handle check recounted from `handle_check.json`: 12 of the 17 offset reads on `M_tall_thin` are 40.7-62.1 deg round the body, with the true
contact 0.07-0.49 cm outside the fitted body circle and 1.9-3.2 cm from the nearest handle point, so those truth points lie on the body wall, not on the handle. Inference: the
category label was carried by the instance pose onto mugs whose handle sits at another azimuth, so the benchmark truth overstates route B's error on `M_tall_thin` (its
offline 41 / 17 / 2 and the 19 "record wrong" episodes here); the truth was not corrected and nothing was recomputed with it. Reading: route B gives the K-GT policy the same
success as the true plan (`M_seen` 18 vs 18, `M_tall_thin` 9 vs 7) and +10.0 points [+1.7, +20.0] over the 2D head on `M_tall_thin`, so the map-prediction loss of S5-1 is
gone; the retained-gain line cannot be judged because K-GT itself is not above C0; the episodes still fail after contact (31 of 60 followed but failed).
Correction (VLA Lead, 2026-12-15): the truth inference above was checked and repaired in S6-1 (section 32). Against `benchmark_truth_v2` the K-Pred-Reg start-point pick
on `M_tall_thin` is 52 / 6 / 0 / 2 (median 2.0 -> 1.4 cm); the closed-loop success counts above do not depend on the truth and were not rerun.

## 31. Affordance-map report: a stand-alone notebook about the map across objects and locations (AFFO-79; Mac, CPU, no GPU, no new experiment)

Branch `agent/vla-engineer/affo-79`. English notebook `report/2026-12-14_affordance_map_report.ipynb` (5 interactive 3D figures, each with a PNG of 1800 px; the words "policy", model names and internal stage numbers are not used on purpose, the report is meant to be taken out of the project). It only re-reads results of sections 26, 28 and 29 and adds no number of its own. Two exchange files for other projects: `report/media/affordance_map_report/template_mug_handle.json` and `registration_example_000.json` (schemas `affordance_map_template/v1`, `affordance_map_registration/v1`). Code: `scripts/report/amap_*.py`, `build_affordance_map_report.py`; test `tests/report/test_affordance_map_report.py` (banned words, quoted numbers, the 30-line reader of the two files).

```bash
python scripts/report/amap_pull.py                       # optional: re-read the small inputs from the NAS (read-only, about 2 MB after slimming)
python scripts/report/build_affordance_map_report.py     # figures, PNGs, the two JSON files, numbers.json, the notebook (about 2 min)
python -m nbconvert --to notebook --execute --inplace report/2026-12-14_affordance_map_report.ipynb
python scripts/report/export_weekly_html.py report/2026-12-14_affordance_map_report.ipynb /tmp/affordance_map_report.html   # self-contained, not tracked
```

(All in the Mac environment of `envs/local/`.) Recomputed from the stored read-outs and truth files: depth-only read-out on `M_tall_thin` 41 / 17 / 2 (hit / offset / wrong), closing / approach median 9.6 / 10.1 deg; `M_seen` 44 / 15 / 1; both match section 28. The paste of the category map on the observed points of example #000 (frame rebuilt from the stored fit) gives the stored read-out point to 0.0 mm. Not measured: a downstream learner trained on the retargeted data; noise of a real depth sensor.

## 32. Benchmark truth repair for the tall-thin mug and offline re-scoring (AFFO-82, S6-1 of AFFO-49; server CPU only, GPU 0 h)

> On `main` this section has the record, the four figures in `report/media/s6_1_truth_audit/`, this section, README entry 43 and the key `s6_1_truth_v2` in
> the two `summary.json` files (VLA Lead, 2026-12-15, after acceptance). The code and tests named below stay on `agent/vla-engineer/affo-82` (`db91254`); run the
> commands from a checkout of that branch. They go into the integration branch `agent/vla-engineer/affo-85` together with S6-2 (section 33).
> Since 2026-12-17 the code is in `main` as well: approval 9 (AFFO-84) chose 1A and the integration branch was merged (`19f2167`); the commands run from `main`.

Record: `docs/vla/2026-12-14_VLA_branch_类别泛化_S6-1_瘦高杯基准真值修正.md` (no main conclusion). S5's benchmark truth point (peak of the category field `category:mug_handle`) lies on the cup body, 3.85-4.02 cm from the handle, in 15 of 120 mug frames (`M_tall_thin` 12/60, `M_seen` 3/60). Cause measured: not the frame azimuth (old frame x axis within 1-14 deg of the handle on these frames) but the field maximum sitting on the body wall when the handle faces away from the robot (field 1.00 on the wall, 0.43 / 0.60 best on the handle). Rule of the new truth `benchmark_truth_v2` (fixed before scoring): a frame whose old truth is > 1.0 cm from the handle gets the frame rotated to the measured handle azimuth AND the label read on handle points only; all other truth files are byte copies (0.5-1.0 cm frames are kept as exceptions, listed in the record). Old truth and old result folders are not touched (sha256 before/after in `old_sha256.json`, `old_files_check.json`). Handle geometry: own finder `affordance_vla/affordance/s6_handle.py` on mesh surface points dumped from the simulator (`affordance_vla/sim/s6_geom_dump.py`, CPU software rendering, benchmark seeds). Code: `affordance_vla/affordance/s6_{handle,audit,truth}.py`, `affordance_vla/viz/s6_figs.py`, `scripts/affordance/s6_1_*.py`, tests `tests/test_s6_{handle,truth}.py`. No existing code path changed; the two `summary.json` files only gained the key `s6_1_truth_v2` (`s6_1_pick_v2.py --apply`).

```bash
# repo root on the server; W=/mnt/nas/xinyizheng/affordance_vla; outputs in $W/runs/rc365_category/s6_1_v1/
bash scripts/affordance/s6_1_run_all.sh            # audit, truth v2, re-score, affected counts, k_pred_pick, figures, old-file check (numpy, ~2 min)
bash scripts/affordance/s6_1_run_all.sh --dump     # also the simulator geometry dump of the 120 frames first (CPU, ~40 min)
python scripts/affordance/s6_1_pick_v2.py --run $W/runs/rc365_category/s6_1_v1 --apply   # writes the s6_1_truth_v2 key into the two summary.json
```

Result (60 frames per cell; hit <= 3 cm / offset 3-10 / wrong, old truth -> v2): old truth is 0.5 cm or less from the handle in 51 of 60 `M_seen` and 46 of 60 `M_tall_thin` frames, 0.5-1.0 cm in 6 and 2, more than 1.0 cm in 3 and 12 (the changed frames). All 15 new points 0.02-0.08 cm from the handle; points moved 4.5-5.3 cm. `M_tall_thin`: B-geo 41/17/2 -> **52/6/2** (hit 68.3 -> 86.7 %, wrong 3.3 %), B-oracle 44/15/1 -> 52/7/1, route A main 5/7/48 unchanged, no_vlm 9/11/40 unchanged, frames_654 14/21/25 -> 15/20/25, 2D head 4/23/33 unchanged, S3-2 0/25/35 -> 0/24/36. The offline line (`M_tall_thin` hit >= 50 %, wrong <= 10 %) is judged the same for every method before and after (B-geo and B-oracle pass; the others do not). `M_seen`: B-geo 44/15/1 -> 47/12/1, 2D head 4/23/33 -> 5/22/33, route A main 2/4/54 -> 3/3/54. Counted, not changed: K-GT closed-loop plans with the contact on the body `M_seen` 3/60, `M_tall_thin` 12/60 (K-GT success on them 2/3 and 1/12); S4-1 training labels more than 1 cm off the handle 16/102 (demonstrated contact off the handle 52/102). `k_pred_pick` recomputed per cell from the episodes: 4/23/33/0 in both cells (as published), 0 of 60 identical errors, 41/60 same class: a coincidence of different data, not a wiring error; against v2 truth K-Pred-Reg `M_tall_thin` 52/6/0/2 (median 2.0 -> 1.4 cm). Old truth files 180/180 hash-identical; no result folder of S5 changed. Not done: roundtrip reference rebuilt for v2, any closed-loop rerun, relabelling of S4-1 data.

VLA Lead acceptance (2026-12-15, round 1 at `db91254`; outputs in `$W/runs/rc365_category/affo82_accept/`): passed. Mac (12-14): two own commits on `be2c8a2`, no
baseline commit, largest new file 180 lines, pytest 1037 passed / 6 skipped, ruff clean, the two `summary.json` only gain `s6_1_truth_v2`, the four figures open and every
panel has data. Server (12-15, after the SSH outage of 12-14 16:31 - 12-15 10:12 UTC): fresh worktree at `db91254`, pytest 1046 passed / 3 skipped, ruff clean; steps 2-8
rerun into `affo82_accept/run/` (geometry linked from `s6_1_v1`, no `--apply`): 309 of 309 output files byte-identical to the engineer's, the four figures byte-identical to
the committed PNGs; old result files unchanged (`s5_2_reg_v1/scores/scores.json` `ae3adc3e...`, S5-4 and S5-1 `eval/summary.json` `3db4e657...`, `2a88118c...`).
Independent plain-numpy check `affo82_accept/acc_s61.json` (no repo code; my own handle finder: points sticking out of the fitted body circle, coarser than the
engineer's): the old manifest sha256 equals the one in the S5-2 record and 180 of 180 old truth files match it; the 15 changed frames lie 3.40-3.67 cm from my handle
under the old truth and 0.02-0.08 cm under v2; no unchanged frame is more than 0.5 cm away (largest v2 distance 0.37 cm); the offline scores of the 2D head, route A main,
B-geo, B-oracle and S3-2 match the record in both cells under both truths; `k_pred_pick` per cell 4 / 23 / 33 / 0 in both, 0 of 60 identical errors, 41 same class.
Spot check (old -> v2, cm from my handle): `M_tall_thin_002` 3.65 -> 0.05, `M_tall_thin_008` 3.40 -> 0.08, `M_seen_013` 3.67 -> 0.02; the kept exceptions `M_seen_008`
0.37 and `M_tall_thin_052` 0.35 (0.53 and 0.83 by the engineer's finder; both at the root of the handle). Truth definition accepted: the label is `mug_handle`, so the
truth belongs on the handle; that the rule was fixed before the scores were seen cannot be checked (code and documents were pushed together). Limitation: route B
itself reads the handle peak of the category map placed at the observed handle azimuth, nearly the rule that defines v2, so B-geo's 86.7 % measures registration to
the category definition, not independent evidence; the independent evidence stays the closed-loop success, which v2 does not change (no rerun). Route A and the 2D
head hardly move under v2. The 15 changed frames come from 3 mugs (appendix figure 04). The roundtrip line drops under v2 (`M_tall_thin` 60/0/0 -> 48/12/0) only
because its reference was not rebuilt for v2 (record section 10).

Use of the new truth (approval 9, option 3A, 2026-12-17): `benchmark_truth_v2` is the default truth for all later offline scoring; the old truth is kept only to reproduce the stage 5 numbers. Route B on `M_tall_thin` is quoted as 52 / 6 / 2 under v2, with the note that route B's read-out rule is nearly the rule that defines v2, so the number is not independent evidence. Closed-loop results are not re-run.

## 33. Direction ablation: does the closed-loop policy use the plan's direction? K-GT-Dwrong / K-GT-Dnone (AFFO-83, S6-2 of AFFO-49; server, GPU 1.849 h through the queue, one closed-loop job at a time)

> On `main` this section has the record, the example figure `report/media/s6_2/example.png`, this section and README entry 44 (VLA Lead,
> 2026-12-16, after acceptance). The code and tests named below stay on `agent/vla-engineer/affo-83` (`083f3fa`); run the commands from a
> checkout of that branch. They go into the integration branch `agent/vla-engineer/affo-85` together with S6-1 (section 32).
> Since 2026-12-17 the code is in `main` as well: approval 9 (AFFO-84) chose 1A and the integration branch was merged (`19f2167`); the commands run from `main`.

Record: `docs/vla/2026-12-16_VLA_branch_类别泛化_S6-2_方向消融.md`. Two new groups on AFFO-66's K-GT checkpoint (`s5_1_K_GT_merged_4000`, not retrained), same scenes, seeds, chunking and `clients=12` as K-GT; cells `M_seen`, `M_tall_thin`,
60 episodes each. **K-GT-Dwrong:** the plan's `approach` and closing line turned 90 deg about the world vertical axis (`R_b^T Rz(90) R_b` in the base frame). **K-GT-Dnone:** both set to zeros (what the S3-1 `keep` switch does
to a slice it does not keep). Only the vector sent to the policy changes (`PlanFeed._given` hook, default unchanged; `plan` and `plan_unedited` are both logged per query); the oracle's measurements keep the true label. K-GT is
AFFO-66's `episodes.jsonl` (not rerun), paired by seed. Config `configs/rc365/s6_2/eval.yaml` (extends `../s5_1/eval.yaml`, adds the two groups). Code: `affordance_vla/analysis/{direction_edit,s6_2_stats}.py`,
`affordance_vla/sim/rc365_plan_feed{,_cat}.py` (hook), `scripts/rc365/{s5_1_client.py (group names),run_s6_2_eval_gpu.sh,s6_2_report.py,s6_2_plot_example.py,s6_2_run_record.py}`. Pre-registration commit `0ab0f06`
(2026-12-15 00:16:04 server local, before the first job at 00:17); only `7c60ce8` (figure and run-record scripts) after it. One old test changed: `test_s5_4_kpred_reg.py::test_client_groups_and_feeds` (group set, `edit=` in the mock).
Outputs only in `$W/runs/rc365_category/s6_2_v1/` (`eval/summary.json`, `eval/table.md`, `figures/example.png`, `run_record.json`).

```bash
# repo root on the server; W=/mnt/nas/xinyizheng/affordance_vla. GPU: queue only, one closed-loop job at a time (look at queue/status.tsv first)
bash scripts/server/submit_queue_job.sh 164 s6_2_eval_K-GT-Dwrong 24000 1 "cards=0 1 2 3 5 6 7" -- env GROUP=K-GT-Dwrong bash $PWD/scripts/rc365/run_s6_2_eval_gpu.sh
bash scripts/server/submit_queue_job.sh 164 s6_2_eval_K-GT-Dnone  24000 1 "cards=0 1 2 3 5 6 7" -- env GROUP=K-GT-Dnone  bash $PWD/scripts/rc365/run_s6_2_eval_gpu.sh
python scripts/rc365/s6_2_report.py                      # summary.json + table.md + plan-vector audit (CPU, standard library)
python scripts/rc365/s6_2_plot_example.py --out $W/runs/rc365_category/s6_2_v1/figures/example.png
python scripts/rc365/s6_2_run_record.py --commit <sha> --prereg-commit 0ab0f06
```

Result (60 paired episodes per cell; successes `M_seen` / `M_tall_thin`): K-GT 18 / 7, **K-GT-Dwrong 15 / 8**, **K-GT-Dnone 19 / 12**. Paired differences to K-GT (success points; direction errors are medians of
per-episode differences in degrees, 95 % bootstrap intervals, 10000 resamples, seed 20261210): Dwrong `M_seen` success -5.0 [-20.0, +8.3], closing line +0.1 [-1.0, +1.7], approach +2.4 [-1.2, +10.6] (26 pairs);
Dwrong `M_tall_thin` +1.7 [-10.0, +11.7], +0.1 [-0.9, +1.8], -1.5 [-10.7, +3.1]; Dnone `M_seen` +1.7 [-11.7, +15.0], -0.0 [-0.6, +0.5], +3.3 [-1.3, +6.9]; Dnone `M_tall_thin` +8.3 [-1.7, +18.3], -0.0 [-0.9, +1.0], -3.9 [-8.0, +1.9].
Pre-registered verdicts: **D-wrong "weak"** on both cells (neither "used" clause met; the approach interval end +10.6 / -10.7 passes +-10 deg, so not "not used"); **D-none "not used"** on both cells. The gripper's closing line at the first event
stays as close to the true line as K-GT's (median error 16.8 / 21.2 deg K-GT, 18.0 / 20.3 Dwrong, 15.5 / 19.3 Dnone) although D-wrong was given a line 90 deg off. First contact <= 5 cm: K-GT 58 / 56, Dwrong 58 / 53, Dnone 58 / 54.
Plan-vector audit: 120 / 120 episodes per group pass (Dwrong 8280 queries, 3721 with a direction, max difference outside approach and closing 0; Dnone 8079 queries, 3121 with a direction, the two fields all zero);
seed / scene mismatches against K-GT 0. The approach direction turned only a median 50 deg (3.6-90.0; `M_seen` 82, `M_tall_thin` 43; corrected at acceptance, the delivery said 56) because K-GT's approach is mostly vertical (closing line median 89.9 deg). Inference: the policy hardly reads the plan's
direction in the closed loop (consistent with S3-1's 0-9 % action change). GPU 1.849 h of 2.0 h (trial 0.183 h + Dwrong 0.833 h + Dnone 0.833 h, cards 3 / 0 / 0). Not done: `D_seen`, other checkpoints, a retrained policy,
turning the approach by a full 90 deg (another axis), a rebase onto the current `main` (this branch holds stage 2-5 code that `main` does not yet have).

VLA Lead acceptance (2026-12-16, round 1 at `083f3fa`, on the server after the SSH outage of 12-16 11:36-15:45 UTC; outputs in
`$W/runs/rc365_category/affo83_accept/`): passed. Three own commits on `be2c8a2`, no platform baseline commit; `affordance_vla/`, `configs/` and
`s6_2_report.py` unchanged after `0ab0f06` (2026-12-15 00:16:04 server local, before the first job at 00:17). Queue: three jobs, no overlap,
11 + 50 + 50 min = 1.85 h <= 2.0 h, all rc 0. Fresh detached worktree at `083f3fa` (`affordance-vla` env): pytest 1060 passed / 3 skipped, ruff
clean, largest changed source file 165 lines. `s6_2_report.py` rerun into a scratch folder: `summary.json` and `table.md` byte-identical to the
delivered ones. Independent check `affo83_accept/lead_recheck_s6_2.py` (standard library, no repo code, own bootstrap `random.Random(7)` with
linear percentiles): 60 / 60 pairs per cell, seed / scene mismatches 0; successes and every median difference equal the table above;
direction-error intervals within 0.1 deg; success intervals one step (1.7 points) apart, as a different resampling gives (Dwrong `M_seen`
[-18.3, +10.0] against [-20.0, +8.3]); verdicts identical. Plan-vector audit by another check: in all 8280 / 8079 queries the other 18 numbers
are equal; Dwrong keeps the vertical component of both fields and turns their horizontal part by 90.0 deg (7439 field values); Dnone zeroes both
fields in all 3121 queries with a direction. Correction (descriptive, not part of the rule): the approach turned a median 50.4 deg over the 3721
queries with a direction (`M_seen` 82.4, `M_tall_thin` 43.0), not 56; so in `M_seen` the approach was turned almost fully and its error moved
+2.4 deg. Example figure opened, six panels with data. Verdict accepted as registered: D-wrong is "weak" only because the approach interval
(about half the episodes have an approach) passes +-10 deg; the closing-line clause is +0.1 deg [-1.0, +1.7] although the given line was turned
about 90 deg.

Conclusion (approval 9, option 2A, 2026-12-17): in the closed loop the K-GT policy does not use the direction the plan gives. The registered verdicts stand (D-wrong weak, D-none not used); D-wrong is "weak" only because the approach interval passes +-10 deg, while the closing-line clause is +0.1 deg [-1.0, +1.7] for a line turned about 90 deg. With the open-loop single-field edits of S3-1 (section 23b), both the open and the closed loop support "the policy uses the plan's position, not its direction".

## 34. Integration branch: AFFO-20 and the stage 2-5 code in one testable branch (AFFO-85, S6-3 of AFFO-49; Mac and server, CPU only, no GPU, no new experiment)

> On `main` this section has only the record, this section and README entry 45 (VLA Lead, 2026-12-14, after acceptance). The integration branch itself, the AFFO-20 record
> `docs/vla/2026-12-02_VLA_branch_第1步_服从计划.md`, the three S6-3 files named below and all code stay on `agent/vla-engineer/affo-85` (`ad63b94` at acceptance, `717c326` since the merge-in of S6-1 and S6-2 on 2026-12-16,
> see the end of this section); approval 9 (AFFO-84)
> decides whether it goes into `main`. Run the commands from a checkout of that branch. S6-1 (AFFO-82) and S6-2 (AFFO-83) are sections 32 and 33 and README entries 43 and 44; their code is in the branch since 2026-12-16.
> Since 2026-12-17 all of it is in `main`: approval 9 (AFFO-84) chose 1A and VLA Lead merged the branch at `717c326` with `--no-ff` (`19f2167`); see the end of this section.

Record: `docs/vla/2026-12-14_VLA_branch_代码整合_S6-3_整合分支.md` (merge plan, every conflict with its resolution, what was dropped, tests, the reproduction table).
Branch `agent/vla-engineer/affo-85`, from `origin/main` (`932f237`); it is **not** in `main` (approval 9, AFFO-84, decides). Only two of the ten code branches are tips: `affo-73` (it contains `affo-20`, 55, 59, 60, 63, 65, 66, 71)
and `affo-72` (S5-3; shares the benchmark commit `aa026a8` with `affo-71`), merged in that order (`11f91de`, `48976b6`, then `main`'s later hand-over commits `c7b8b43`). No baseline commit on any of them. AFFO-45 (the AFFO-43 line) is not merged. S6-1 (AFFO-82) and S6-2
(AFFO-83) were not accepted when this was delivered; VLA Lead merges them afterwards (sections 32 and 33, README entries 43 and 44 are theirs).
Conflicts were all in documents or `pyproject.toml`: `EXPERIMENTS.md`, `docs/vla/README.md` and the S5-3 / S5-4 records keep `main`'s text (it carries the acceptance parts and sections 27-31); the ruff `per-file-ignores` list keeps both sides' entries.
`git diff origin/main -- EXPERIMENTS.md docs/` before this section: additions only (one new record, `2026-12-02_VLA_branch_第1步_服从计划.md`, 204 lines). Against `main` the branch adds 320 files (303 new, 17 changed, +28 506 / -60 lines); no code was dropped.
New files of this issue: `scripts/affordance/s6_3_reproduce_reported.py` (+ `tests/affordance/test_s6_3_reproduce.py`), `scripts/affordance/s6_3_server_repro.sh`.

```bash
# Mac (affordance-vla-sim): tests, lint, and the reported S5 numbers re-derived from the files that are in git (18 checks)
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python -m pytest -q && ruff check .
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/affordance/s6_3_reproduce_reported.py
# server (worktree of the branch; W=/mnt/nas/xinyizheng/affordance_vla): tests, lint, byte-for-byte reproduction from the NAS inputs (about 10 min, one core)
source envs/server/project_env.sh && export PYTHONPATH=$PWD && python -m pytest -q && ruff check .
RC365_PYTHON=/data/xinyizheng/envs/robocasa365/bin/python python -m pytest -q tests/affordance/test_category_truth.py   # needs the old env's interpreter, see the record
bash scripts/affordance/s6_3_server_repro.sh    # writes only $W/runs/rc365_category/s6_3_repro/ (new folder; it refuses to overwrite)
```

Results. Tests: server 1066 passed / 3 skipped (the skips are two simulator tests and a legacy one that needs `open3d`; the two simulator tests pass with the old `robocasa365` env: 3 + 3 passed), Mac 1057 passed / 6 skipped, ruff clean on both.
Reproduction with the merged code, all **byte-identical** to the files of the original runs: route B B-geo / B-oracle predictions on the 120 benchmark frames (120 / 120 and 120 / 120) and the truth-map round trip (180 / 180), `s5_2_reg_v1/scores/scores.json`
(B-geo on `M_tall_thin` 41 / 17 / 2, `M_seen` 44 / 15 / 1; B-geo minus S3-2 head +68.3 points [+56.7, +80.0]); the S4-1 mug transfer check (503 grasps, landing 0.9443, closing axis median 11.96 deg); `summary.json` of S5-1 and of S5-4 from the stored `episodes.jsonl` (all paired differences).
On the Mac alone, from `readouts_b_geo.json` and the stored per-frame rows (S5-2, S5-3): 18 of 18 checks equal (counts, medians to the last digit, paired differences and intervals). Not reproduced: the closed-loop episodes themselves (GPU, simulator); the S6-1 correction of the tall-thin benchmark truth (the 41 / 17 / 2 is the number before it).

VLA Lead acceptance (2026-12-14, round 1 at `ad63b94`; outputs in `$W/runs/rc365_category/affo85_accept/`): passed. On GitHub `main` is still `932f237` and the branch is
`ad63b94`; `932f237`, `affo-73` (`be2c8a2`) and `affo-72` (`62a7c59`) are its ancestors and `affo-66` (`9524c49`) is in `affo-73`; the 80 commits of `main..ad63b94` hold no
platform baseline commit. Of the 326 files that differ from `main`, 294 have the blob of the `affo-73` tip and 25 that of the `affo-72` tip, so no code file was edited by hand
in the merge; the other seven are `EXPERIMENTS.md` and `docs/vla/README.md` (`main` plus section 34 / entry 45), `pyproject.toml` (`main`'s list, then the `affo-73` entries,
then one S6-3 entry; the `affo-72` list is a subset), the S6-3 record and the three S6-3 files. `git diff 932f237 ad63b94 -- EXPERIMENTS.md docs/`: +320 / -0.
Tests: a fresh server worktree at `ad63b94` with the server env, 1066 passed / 3 skipped, ruff clean; on the Mac, the binary diff applied to a `main` checkout gives tree
`50eb5cd` (the tree of `ad63b94`), then 1057 passed / 6 skipped (the six skips listed in the record), ruff clean, `s6_3_reproduce_reported.py` 18 / 18; no source file over
500 lines. My own re-runs with the branch's code: `s5_2_register.py --mode b_geo` on the 120 benchmark frames, 120 / 120 prediction files byte-identical; scored with the
stored S3-2, B-oracle and round-trip predictions, `scores.json` byte-identical (`M_tall_thin` 41 / 17 / 2, `M_seen` 44 / 15 / 1; S3-2 head 0 / 25 / 35 and 1 / 28 / 31);
`s5_4_report.py`, `summary.json` byte-identical (successes `M_seen` / `M_tall_thin`: C0 22 / 6, K-GT 18 / 7, K-Pred 7 / 3, K-Pred-Reg 18 / 9). The four summary files in the
engineer's `s6_3_repro/` have the same sha256 as the originals. The delivery has no figures. Not checked: the closed loop itself (GPU, simulator); the 41 / 17 / 2 is still
under the old tall-thin truth that S6-1 corrects.

Merge-in of S6-1 and S6-2 (VLA Engineer, 2026-12-16; branch tip `717c326`). After both were accepted the branch took four merges on top of `ad63b94` (first parent):
`3c131e4` (`main` at `783b639`), `1dde6fd` (`affo-82` at `db91254`, S6-1), `10cf1e4` (`main` at `0ef08a9`), `717c326` (`affo-83` at `083f3fa`, S6-2). The two `main` merges also
bring what reached `main` after `932f237`: the AFFO-81 rim template and report code, the weekly review of AFFO-86 and the S6-1 / S6-2 documents. Conflicts again only in
documents and `pyproject.toml` (documents keep `main`'s text; the ruff `per-file-ignores` keep both sides). No baseline commit; `main` was not touched.

VLA Lead acceptance of the merge-in (2026-12-16, at `717c326`; outputs in `$W/runs/rc365_category/affo85_merge_accept/`): passed. Every file of the tip was compared with
its possible sources (`ad63b94`, `main` `0ef08a9`, `affo-82`, `affo-83`, merge base `932f237`; script `lead_provenance_85.py`, result `provenance.json`): 0 files without a
source. 585 files are the same in all of them; of the files changed on one side only, 306 have the blob of `ad63b94`, 34 that of `main`, 16 that of `affo-82` and 10 that
of `affo-83`; 9 files changed by both `ad63b94` and `main` are identical on both sides; 4 files (`rc365_plan_feed.py`, `rc365_plan_feed_cat.py`, `s5_1_client.py`,
`test_s5_4_kpred_reg.py`) have the `affo-83` blob, and for them `ad63b94` equals `be2c8a2`, the base of `affo-83`, so the S6-2 change is the only one; `pyproject.toml`
differs from `ad63b94` by exactly the S6-1 and S6-2 E501 entries. So no code file was edited by hand in the merges. `git diff 0ef08a9 717c326 -- EXPERIMENTS.md docs/`: only
the AFFO-20 record (204 lines) is added. Tests: fresh server worktree at `717c326`, 1110 passed / 3 skipped, ruff clean; Mac (engineer, from `git archive`) 1101 passed /
6 skipped. Re-runs with the merged code: `s6_2_report.py` on the stored S6-2 episodes, `summary.json` and `table.md` byte-identical to `s6_2_v1/eval/`; S6-1 steps 2-8
(geometry linked from `s6_1_v1`, no `--apply`), 309 of 309 output files byte-identical to `s6_1_v1/`, and the figures regenerate with a clean `git status`. Not checked:
the closed loop itself (GPU). Whether the branch goes into `main` is approval 9 (AFFO-84).

Merged into `main` (2026-12-17, approval 9 option 1A): merge `19f2167` of `main` `6d7dcca` and the branch at `717c326`, `--no-ff`, no conflicts; it adds 322 files and changes 17 (code, tests, configs, `pyproject.toml` and the AFFO-20 record `docs/vla/2026-12-02_VLA_branch_第1步_服从计划.md`); AFFO-45 is not in it. Tests of the merged tree `318511f`: Mac (`affordance-vla-sim`) 1101 passed / 6 skipped, ruff clean; server (fresh worktree, the same tree, env `affordance-vla`) 1110 passed / 3 skipped, ruff clean (logs in `$W/runs/rc365_category/affo84_merge_main/`). The branch is kept. New task branches start from `main`.

## 35. Affordance-map report, more on mug grasping: the handle grasp in detail, and a rim template checked in the simulator (AFFO-81; Mac for the report, server CPU only for the simulator, no GPU)

Branch `agent/vla-engineer/affo-81`. Extends the notebook of section 31 (same file `report/2026-12-14_affordance_map_report.ipynb`, new sections 8-12; sections 1-7 keep their conclusions and numbers, `numbers.json` only gains keys). Question from the project lead: the demonstrated handle grasp is low on the handle, not what a person does; is there a rim grasp, and does the map generalise to tall, short, fat and thin mugs?

- **Handle grasp** (section 8, no simulator): the 103 demonstrated grasps of the 12 source mugs, exported by `scripts/affordance/handle_demo_grasps.py` (server, CPU) to `$W/runs/affordance_map_report/handle_demos_v1/` (`grasps.json`, `mugs.npz`). 75 on the handle, 28 on the body wall; 60 of the 75 (80 %) in the lower half of the handle, median 39 % of its height.
- **Rim template** (section 9): `category:mug_rim`, geometry only (`affordance_vla/affordance/mug_rim.py`, test `tests/affordance/test_mug_rim.py`): ring at category z = 1, radius 1; score 0 within 45 deg of the handle, else (1 - cos phi) / 2; closing radial, approach down. No demonstration.
- **Rim from depth** (section 10): the registration of section 28 is reused; rim height / radius errors against the true category frame, recomputed from the stored read-outs (`scripts/report/amap_rim.py`): stretched mug 59 frames with a fit, height max 0.04 cm, radius max 0.23 cm; unstretched 60 frames, 0.06 / 0.37 cm. Second layer: the real rim of the 12 source mugs differs from the frame's ring in radius by 0.08 cm (median), -0.53 to +0.30 cm.
- **Simulator** (section 11): `scripts/affordance/mug_rim_sim.py` with `configs/affordance/mug_rim_v1.yaml` (24 source scenes of CoffeeSetupMug x 5 shapes x 2 yaw seeds = 240 attempts, 12 CPU processes, 34 min). The configuration was committed (server commit `c8fab65`, 21:14) before the registered run started (first attempt 21:21; the times are tracked in `report/media/affordance_map_report/inputs/rim_sim/run_times.json`, written by `scripts/report/amap_pull_b.py`). **Disclosed:** 12 pilot attempts (scenes 0 and 9, folders `rim_pilot_a`, `rim_pilot_b`) were run before; they exposed one mistake in the script's outcome rule (it compared the mug origin with the hand, wrong for tall mugs; now the grasped rim point is compared, `hold_gap_m` 0.03). No parameter was tuned for the success rate. **Result:** 131 of 240 successes (seen 25, tall_thin 33, short_wide 23, tall_wide 24, short_thin 26, each of 48); failures: arrival 53, slipped 47, not_lifted 3, knocked 2, scene error 4 (scene 61: the wide mugs do not fit that counter spot). 131 of the 183 attempts where the hand reached the grasp pose (post-hoc recount, not a registered rate). Not analysed: why the 47 slipped. The simulator's task check was true in 2 attempts (the carry is the demonstration's own path, not a result).

```bash
# server (estar), repository worktree, CPU only
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
"$RC365_PYTHON" scripts/affordance/handle_demo_grasps.py --out $W/runs/affordance_map_report/handle_demos_v1
"$RC365_PYTHON" scripts/affordance/mug_rim_sim.py --config configs/affordance/mug_rim_v1.yaml     # new folder runs/affordance_map_report/rim_v1; never overwrites an attempt
"$RC365_PYTHON" scripts/affordance/mug_rim_sim.py --config configs/affordance/mug_rim_v1.yaml --summary
# Mac (affordance-vla-sim): pull the small results, rebuild, execute, export
python scripts/report/amap_pull_b.py
python scripts/report/build_affordance_map_report.py
python -m nbconvert --to notebook --execute --inplace report/2026-12-14_affordance_map_report.ipynb
python scripts/report/export_weekly_html.py report/2026-12-14_affordance_map_report.ipynb /tmp/affordance_map_report.html
```

Outputs on the NAS: `$W/runs/affordance_map_report/{handle_demos_v1,rim_v1,rim_pilot_a,rim_pilot_b}/` (`rim_v1/attempts/*.json` one record per attempt, `moments/`, `frames/`, `config.json`); the tracked `attempts.json` keeps only the last line of a scene-error traceback (no file paths); log `$W/logs/affo81_rim_v1.log`. Tracked in the repository: `report/media/affordance_map_report/inputs/{handle_demos,rim_sim}/`, `rim_frames/`, `template_mug_rim.json`, `registration_rim_example_000.json`. Test: `tests/report/test_affordance_map_report.py` (also reads both templates with the 30-line reader; recounts the simulator successes from the attempt records). Not measured: a real gripper or mug, why attempts slipped, any downstream learner.

Round 2 (2026-12-14, same branch): presentation only, `numbers.json` and all numbers unchanged. Figures 2, 5, 6-10 are laid out on the notebook's 1100 px canvas with a perspective camera (`amap_figs.zoom`) so the mugs fill most of the width; the PNG is rendered at 1800 px from that layout (`ex000_style.export_png(..., scale=1800/1100)`). New Figure 10b (`fig10b_rim_closeup`): the two fingers on both sides of the wall at the rim. Images of earlier reports (cropped without headers and footers by `python scripts/report/amap_earlier.py` into `report/media/affordance_map_report/earlier/`, captions in `scripts/report/amap_text_c.py`): sections 2, 3, 5, 9 and a new appendix, section 13. One table of section 12 had `|` inside a cell and did not render; fixed.

Round 3 (2026-12-14, same branch): presentation only, numbers unchanged. Figure 2 is two rows of three, each mug packed by its own width and cropped to its size; Figure 5 is 2 x 2 with a two-row legend and the path colours named under each panel; Figure 7 has its labels below the scene; Figure 10b is zoomed on the gripper and the wall; the caption of the first earlier-report image now gives the drawer handle `CabinetHandle001` (landing 0.000, axis 24.4 deg) next to the pooled held-out landing 0.345. Rebuild with the same command.

## 36. Does the plan's direction add information, and does a precise direction matter? (AFFO-89, S7-1 of AFFO-49; server CPU only, GPU 0 h, no new episode)

Record: `docs/vla/2026-12-24_VLA_branch_方向_S7-1_冗余度与有用度.md`. Branch `agent/vla-engineer/affo-89` (from `main` `db47b64`). Reads existing files only (S4-1 labels and instance surfaces, the S5-1 / S5-4 / S6-2 `episodes.jsonl`);
outputs only in `$W/runs/rc365_category/s7_1_v1/` (`redundancy/`, `usefulness/`, `figures/`; figures also in `report/media/s7_1/`). Config `configs/rc365/s7_1/analysis.yaml`. Code: `affordance_vla/analysis/s7_1_{samples,geometry,redundancy,stats}.py`,
`scripts/affordance/s7_1_{run,figures}.py`, tests `tests/analysis/test_s7_1.py`. Pre-registration commit `df92d42` (2026-12-24 22:12:20 server local; rules, thresholds, the geometric default, the verdict rule, the code and its tests), before any residual was computed or any `success` field was read; after it only `s7_1_figures.py` and the documents.

```bash
# repo root on the server (worktree of agent/vla-engineer/affo-89); W=/mnt/nas/xinyizheng/affordance_vla; CPU only
source envs/server/project_env.sh; export PYTHONPATH=$PWD
python scripts/affordance/s7_1_run.py --config configs/rc365/s7_1/analysis.yaml --part redundancy
python scripts/affordance/s7_1_run.py --config configs/rc365/s7_1/analysis.yaml --part usefulness
python scripts/affordance/s7_1_figures.py --config configs/rc365/s7_1/analysis.yaml
```

Part 1 (K-GT training samples: 102 demonstrations + S4-1 type a + type b per task; mug 332, drawer 275; contacts lie on the instance surfaces, 0.00 cm for the mug, <= 0.9 cm for the drawer handle): the plan's closing line against the surface-only default (outward normal, made perpendicular to the bar axis for a handle-like patch): median 75.1 deg for the mug (<= 30 deg: 13 %), 60.3 deg for the drawer handle (37 %); approach (direction) 68.7 / 79.8 deg. Same instance, contacts within 1 cm, closing or approach differing by >= 30 deg: mug 41 of 332 samples (14.5 % of the 283 that have a neighbour; contact groups with 1 / 2 / 3 directions: 30 / 7 / 1), drawer 2 of 275 (1.8 % of 113; 37 / 1 / 0). Registered readings: default direction "not determined" for both; same contact "partly" (mug), "redundant" (drawer).
Part 2 (mug cells x seven groups, 840 episodes; 751 with a closing-line error, 518 with an approach error; tertiles inside each group x cell, cluster bootstrap over (cell, index), 10000 resamples, seed 20261210): low-error third minus high-error third success, closing line **+5.7 points [-5.7, +17.1] (62/245 vs 48/245): "weak"** (registered rule: >= 10 and the interval excludes 0 = useful; < 5 and the interval contains 0 = not visible); approach +3.6 [-9.2, +16.2] (43/169 vs 37/169): "not visible". Position controls (not part of the verdict): closing +2.7 [-9.5, +14.9] (first event within 5 cm) and +2.3 [-9.9, +14.6] (position strata). By cell: `M_seen` +18.7 [+2.8, +33.6], `M_tall_thin` -7.4 [-22.7, +7.6]. Failure classes (840): success 156, followed_failed 492, not_followed 80, record_wrong 112. Observational association, one seed, 60 episodes per cell.

Accepted and merged into `main` (VLA Lead, 2026-12-24; merge commit `1899fbb`, `--no-ff` of `929f3a8`; Mac 1108 passed / 6 skipped, server 1117 passed / 3 skipped, ruff clean; same tree `035b658` on both). Independent recheck (`$W/runs/rc365_category/affo89_accept/`, standard library and numpy only for part 2; own geometry and same-contact count for part 1, repository code only to load surfaces and the drawer handle map): every number above is reproduced; the residuals equal the delivered ones to 0.0 deg for all 607 samples; the counterfactual label files align with the sorted sample names (0 mismatches). Two notes: the class "success" (156) counts episodes that followed the plan and succeeded; there are 166 successes in all (3 more in not_followed, 7 in record_wrong). In the example figure the contact of `demo_CoffeeSetupMug_0000` is on the mug handle, but its 1.5 cm neighbourhood takes in the body wall and is classed wall-like, so the default uses the wall normal; the large residual medians partly measure this closed-form default, which is why the record reads them next to the same-contact test and not alone.

## 37. Same contact point, different directions: scripted demonstrations for a direction-reading policy (AFFO-90, S7-2 of AFFO-49; server CPU only, GPU 0 h, no training)

Record: `docs/vla/2026-12-24_VLA_branch_方向_S7-2_同点不同方向示范.md`. Branch `agent/vla-engineer/affo-90` (from `main` `db47b64`). Config `configs/affordance/s7_2_directions.yaml`, committed (`7734b97`, 2026-12-24 22:10:28 server local) before the batch (22:10:41, 12 processes, about 83 min, 13.1 process-hours). Outputs only in `$W/runs/rc365_category/s7_2_v1/` (`counterfactual/{attempts,samples,failed,lerobot_dir}`, `report/`, `figures/`, `format_check/`, `checksums_{before,after}.txt`; 1.1 GB); figures also in `report/media/s7_2/`. Code: `affordance_vla/sim/rc365_dir.py`, `affordance_vla/affordance/direction_plan.py`, `affordance_vla/analysis/s7_2_stats.py`, `affordance_vla/viz/s7_2_example.py` (and a default-off `standoff: approach` option in `rc365_rim.py`); scripts `scripts/affordance/s7_2_{gen_directions,report,figures}.py`, `s7_2_checksums.sh`; format-check config `configs/rc365/s7_2/data.yaml`; tests `tests/sim/test_rc365_dir.py`, `tests/affordance/test_direction_plan.py`, `tests/analysis/test_s7_2_stats.py`.

```bash
# repo root on the server (worktree of agent/vla-engineer/affo-90); W=/mnt/nas/xinyizheng/affordance_vla; CPU only, <= 12 processes
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
"$RC365_PYTHON" scripts/affordance/s7_2_gen_directions.py --config configs/affordance/s7_2_directions.yaml
"$RC365_PYTHON" scripts/affordance/s7_2_gen_directions.py --config configs/affordance/s7_2_directions.yaml --replan
"$RC365_PYTHON" scripts/affordance/s7_2_gen_directions.py --config configs/affordance/s7_2_directions.yaml --assemble
"$RC365_PYTHON" scripts/affordance/s7_2_figures.py --config configs/affordance/s7_2_directions.yaml --step frames
source envs/server/project_env.sh; export PYTHONPATH=$PWD
python scripts/affordance/s7_2_report.py --config configs/affordance/s7_2_directions.yaml
python scripts/affordance/s7_2_figures.py --config configs/affordance/s7_2_directions.yaml --step draw
python scripts/rc365/s5_1_build_data.py --config configs/rc365/s7_2/data.yaml --stage tables bundles check
python scripts/affordance/s7_2_verify_bundle.py --config configs/affordance/s7_2_directions.yaml
# watch one episode (offscreen, writes an mp4)
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
"$RC365_PYTHON" scripts/affordance/s4_1_replay_counterfactual.py --config configs/affordance/s7_2_directions.yaml --sample cf_CoffeeSetupMug_0000_roll_deg_-45 --video /tmp/replay.mp4
```

Design: 102 training scenes of the mug x handle grasp (pretrain human demonstrations with a lift event; 67, 72, 94 have none) x six direction variants (`yaw:0` = demonstrated direction, `roll:-45/-30/30/45/60` = the grasp turned about the hand's own approach axis through the grasp centre; the contact point is unchanged) = 612 attempts. Scripted grasp (AFFO-81 machinery), carry and place by object-centric retargeting of the original demonstration (S4-1), whole episode in the simulator, kept only if the environment's task check succeeds, replayed again from the written actions. The plan of each kept episode (contact, closing line, approach, base frame at the event step) carries the commanded direction; the map's values stay as `template_*`, the event-hand values as `event_*`.

Result: **215 kept episodes** (49944 frames, LeRobot + plan table; the S5-1 builder's check passes). Kept per variant (of 102): `yaw:0` 54, `roll:-30` 39, `roll:30` 40, `roll:-45` 28, `roll:45` 32, `roll:60` 22. Failures: arrival 117, slipped 124, task not done 81, not lifted 58, knocked 16, error 1; replay failures 0. Pre-registered targets, all reached: (a) scenes with a kept pair of closing lines >= 30 deg apart 59 / 102 = 57.8 % (>= 50 %); (b) median closing-line difference over the 262 kept pairs 45.0 deg (largest pair per scene: 60.0 deg), >= 30; (c) executed vs planned closing line median 0.24 deg (p90 1.39, max 12.98), far below one third of (b). Five random kept episodes replayed in fresh processes: all succeed, state deviation 0.00; checksums of all inputs before and after are identical.

Not as clean as the targets suggest: (1) only `roll` variants beyond the demonstrated direction, so the approach direction is the same in all episodes of a scene and only the closing line varies; `yaw` turns of 45 deg or more fail on arrival in the pilot (hand and fingers hit the mug), and `roll:-60` kept 0 of 12 in the pilot and was dropped; (2) pilots A (yaw) and B (roll) used episodes 0-11, which are also in the batch; (3) the image map's direction channels still hold the category template, only the plan vectors carry the episode's direction; (4) the first labels took the direction from the hand pose at the event step, 11 steps after closing, which differs from the commanded one by a median 8.4 deg (max 44.9); fixed after the batch (`2620fae`, `--replan`, now 1e-6 deg), targets (b)(c) use the commanded direction and did not change; (5) the plan's contact is 1.8 cm (p90 2.9, max 4.3) from the gripper at the event step (K-GT: 0.0); (6) the kept counts are the scripted grasp's success rate, not a policy's, and unequal across variants. (7) Round 1 of the review found that the bundle and the format-check plan tables were written before `--replan` and still held the event-hand direction (`write_bundle` never overwrites; I missed its `FileExistsError`). Reworked: the old `lerobot_dir/` and `format_check/` kept as `*_eventhand_stale`, assembled and checked again, the assembly now refuses labels whose `plan_source` is not `commanded_grasp`, and `s7_2_verify_bundle.py` checks every episode: bundle and plan table vs the commanded direction <= 5e-15 deg, `plan_source` all `commanded_grasp`, `event_*` keys in 215 / 215, lengths equal; input checksums again identical (`checksums_after_rework.txt`). (8) Sensitivity: in 34 of the 215 kept episodes the mug was moved > 1 cm or tilted > 5 deg before the fingers closed; without them target (a) is 50 / 102 = 49.0 % (by the registered rule it stays 59 / 102, reached; `report/sensitivity.json`). The half-written folder of the `error` attempt (`samples/CoffeeSetupMug/cf_CoffeeSetupMug_0024_roll_deg_-30`, no `record.json`) is left in place and not read by the assembly. Training on this data is for approval 11 (S8-1).

Accepted in round 2 and merged into `main` (VLA Lead, 2026-12-25; merge commit `21421d1`, `--no-ff` of `b549dd9`; Mac 1137 passed / 6 skipped, server 1146 passed / 3 skipped, ruff clean, same tree `7fdab0f` on both; logs `$W/runs/rc365_category/affo90_merge_main/`). Round 1 found the LeRobot bundle and the format-check plan tables assembled before `--replan`, so they carried the event-hand direction (median 8.4 deg, max 44.9 deg from the commanded one); round 2 rebuilt them (stale copies kept as `lerobot_dir_eventhand_stale/`, `format_check_eventhand_stale/`) and added an assembly guard. Independent checks (`$W/runs/rc365_category/affo90_accept/`, `round2/`): every registered number recomputed from the attempt rows; pair angles equal the designed roll angles; the rebuilt bundle's closing and approach equal the commanded plan (0.0 deg) for all 215 episodes; six random kept episodes replayed in fresh processes, all successful with zero state deviation; old-data checksums recomputed after the rework equal the pre-run ones.
