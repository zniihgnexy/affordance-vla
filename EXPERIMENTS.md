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

## 12. RoboCasa365 plan obedience (Pipeline v4 step 1 (4b), AFFO-20; server)

Record: `docs/vla/2026-12-02_VLA_branch_第1步_服从计划.md`. Does the action follow a plan, and does a right plan raise the
success rate? Four 12000-step fine-tunes of the AFFO-16 base policy (QwenOFT + LoRA, step 48000, new optimiser, 200 warm-up steps then
cosine, peak learning rates halved), one seed, the same data (`configs/rc365/data_registry_affo20`: MimicGen weight 1.0, human demonstrations
1.5), the same entrypoint `scripts/rc365/run_train_plan_gpu.sh`; they differ only in `configs/rc365/plan_obedience/R{0,1,2,3}.yaml`:
R0 no plan, R1 plan embedding (route A), R2 route A + moved plans, R3 plan drawn on the images (route D) + moved plans. Cap 40 GPU hours,
one card at a time, queue priority 164. The plan (21 numbers, base frame) is defined in `affordance_vla/plan/rc365_plan.py`.

```bash
# labels (CPU): the three pick tasks AFFO-15 did not scan, the faucet again with its on/off joint, then the per-step plan table and statistics
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
"$RC365_PYTHON" scripts/data/rc365_extract.py --config configs/rc365_plan/extract_picks.yaml     # 324 episodes, 24 processes, minutes
"$RC365_PYTHON" scripts/data/rc365_extract.py --config configs/rc365_plan/extract_faucet.yaml    # 107 episodes, joint_suffix: handle_joint
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/build_plan_table.py        # -> $W/runs/rc365_plan/plans_v2/ (+ summary.json: counts)
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/build_plan_stats.py        # -> $W/runs/rc365_plan/plan_stats_v2.json (evaluation's plan)
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/check_plan_oracle.py   # evaluation plan vs the demonstrations' contacts
# checks (CPU): loader with the hook; counterfactual and drawing figures; the evaluation path with a zero-action policy
PYTHONPATH=$W/repos/starVLA_rc365:. /data/xinyizheng/envs/starvla/bin/python scripts/rc365/check_plan_loader.py --config configs/rc365/plan_obedience/R2.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/plot_counterfactual_paths.py --out report/media/weekly_2026_11_30/plan_obedience
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/draw_plan_check.py [--shift]
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/check_plan_eval_cpu.py --tasks OpenDrawer PickPlaceCounterToStove
# trial (GPU job): route A numerical check on the real checkpoint, then 300 steps of R2 and R3 (peak memory, step time)
bash scripts/server/submit_queue_job.sh 164 rc365_affo20_trial 40000 1 "cards=1 2 3 5 6 7" -- bash $PWD/scripts/rc365/run_plan_trial_gpu.sh
# training (restartable: the same RUN continues from its latest checkpoint)
bash scripts/server/submit_queue_job.sh 164 rc365_affo20_R2 40000 1 "cards=1 2 3 5 6 7" -- \
    env RUN=affo20_R2 CONFIG=configs/rc365/plan_obedience/R2.yaml bash $PWD/scripts/rc365/run_train_plan_gpu.sh
# evaluation: A with the true and the moved plan, B with the true plan; MODE A | D | none (R0)
bash scripts/server/submit_queue_job.sh 164 rc365_affo20_eval_R2 40000 1 "cards=1 2 3 5 6 7" -- \
    env TRAIN=affo20_R2 MODE=A bash $PWD/scripts/rc365/run_eval_plan_gpu.sh    # -> $W/runs/robocasa365_eval/affo20_R2_plan_{A,B}/
python scripts/rc365/summarise_plan_eval.py --model R0=affo20_R0 --model R1=affo20_R1 --model R2=affo20_R2 --model R3=affo20_R3 \\
    --out $W/runs/rc365_plan/eval_tables_all4
python scripts/rc365/plot_plan_follow.py --model R0=affo20_R0 --model R1=affo20_R1 --model R2=affo20_R2 --model R3=affo20_R3 \\
    --out report/media/weekly_2026_11_30/plan_obedience     # reach_rates.png / .json
# a recorded episode, true plan and moved plan side by side (CPU): scripts/rc365/render_plan_episode.py, see its docstring
```

Evaluation: every episode seed is `crc32(1234/task/index)` as in AFFO-16/19. `plan.given`: `true` (the plan points at the ground-truth contact),
`moved` (10 cm in a random direction drawn from the episode seed); the record of each episode has `plan` (distance to the true and the moved
contact at the first event: gripper closed, or a finger touched a handle or knob; within 3 cm = reached). `record_states: 3` writes the
simulator states of the first three episodes of every cell under `<eval run>/states/<task>_<cond>_<given>_<index>/`: `model.xml.gz`
(`env.sim.model.get_xml()`), `ep_meta.json`, `states.npz` (`states`: one flattened `sim.get_state()` per environment step, float32, row 0 =
after reset), `actions.npy` (executed 12-d actions), `episode.json` (seed, result, the plan given at every policy query). Off by default
(no `record_states`, no `plan` section: the records are those of AFFO-16/19).

## 13. Interface diagnostics: Q1 re-score and Q7 open-loop gain (AFFO-53, S1-2 of AFFO-49; server)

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

## 14. Plan injection routes: additive, FiLM, map token, drawn on the image (AFFO-55, S2-2 of AFFO-49; server)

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
# 3. closed loop of one route, plan moved 10 cm as plan_eval_A (GPU queue job, 12 simulator clients, about 1.2 h; NAME=R2 R3 F M)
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
actions equal the base model's. Result: no route's open-loop gain beats the random-direction control by more than 0.04; FiLM has the highest gain (0.49,
control 0.48) and the highest closed-loop f (0.65 [0.52, 0.82]); the map token barely uses the plan (gain 0.04, f 0.22). The open-loop job loads several
routes in one process: its first run failed on a hook clash (fixed, `tests/rc365/test_s2_2_injection.py`).

## 15. Plan content levels: how much of the 3D plan does the policy use? (AFFO-59, S3-1 of AFFO-49; server)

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
