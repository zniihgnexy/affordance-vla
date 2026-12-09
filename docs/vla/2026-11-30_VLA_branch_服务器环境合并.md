# 服务器环境合并（决定 24B，AFFO-33 第一段）

2026-11-30。项目负责人在 AFFO-2 问题 24 选了 B：服务器也是一个项目一个环境。这一段只用 CPU，没有碰旧的 4 个环境
（`starvla`、`robocasa365`、`libero`、`hot3d`），也没有碰 AFFO-20。旧环境的脚本和指向它们的脚本一行没改；第二段
（把脚本改指向新环境）要等 VLA Lead 放行。

## 结果

新环境 `/data/xinyizheng/envs/affordance-vla`（Python 3.10，8.8 GB）。以 `starvla` 为底，starVLA 训练用到的 189 个包
**一个版本都没改**（`requirements_project_base.txt`，由 `starvla` 的 `pip freeze` 得到），再加 LIBERO、HOT3D 和 RoboCasa365 需要的包。
RoboCasa365 自己写死的 numpy 2.2.5、mujoco 3.3.1 等和 starvla 冲突，装在环境外的目录（`$W/cache/rc365_pydeps`，425 MB），
只有 `source envs/server/project_env.sh rc365` 才把它放到前面，用法和 AFFO-24 在 Mac 上的做法一样。LIBERO 同理：numpy 1.24.4
放在 `$W/cache/libero_pydeps`（69 MB），原因见下。

| 旧环境 | 结果 | 怎么合的 / 为什么没合 |
|---|---|---|
| `starvla` | **合进去了（做底）** | 189 个 pin 的版本全部不变；新增 21 个包（LIBERO、HOT3D、RoboCasa 客户端用）。`flash_attn` 和 `starVLA`（editable，`repos/starVLA`）同样装上。 |
| `libero` | **合进去了** | `mujoco 3.2.3`、`robosuite 1.4.0`、`bddl`、`gym 0.25.2` 等装进环境。两处不同：① torch 2.2.2(CPU) 变成环境的 2.6.0。2.6 起 `torch.load` 拒读 LIBERO 的起始状态 pickle（实测报 `Weights only load failed ... Unsupported operand 149`），所以 `project_env.sh libero*` 设 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`，设了以后能读，回放一致；② numpy 1.24.4 换成 starvla 的 1.26.4 之后，仿真状态和渲染在末位上不同（下表），所以 `libero*` 把 numpy 1.24.4 放在最前面，之后逐字节一致。 |
| `hot3d` | **合进去了** | `hand_tracking_toolkit`（同一个 commit）、`trimesh 4.4.9`、`webdataset 0.2.100`、`braceexpand` 装进环境；环境里的 torch、scipy、matplotlib、opencv、pillow 比旧环境新（14 个包版本不同，见下），demo 的输出一致。 |
| `robocasa365` | **合进去了（并存，不在环境的 site-packages 里）** | `robocasa/__init__.py` 自己断言 numpy==2.2.5 和 mujoco==3.3.1，所以两者和 robosuite 1.5.2、RoboCasa 1.0.1（NAS 上同一份 checkout）、lerobot 0.3.3、datasets 等 24 个包一起放在环境外的目录。**没有合进环境本体的：** torch 仍是环境的 2.6.0（旧环境 2.7.1；lerobot 要求 <2.8，满足），所以 torchvision、triton、CUDA 库也是 cu124 的版本；Python 3.10（旧 3.11），所以 pyarrow 是 3.10 上最新的 25.0.1（旧 26.0.1）；`torchcodec 0.5` 没装（配 torch 2.7，仓库代码用 `av` 解视频，没用到）。没装也没测的：tianshou、pygame、hidapi、evdev、rerun-sdk、gdown、flask 等（robocasa `setup.py` 列了，仓库脚本没有 import）。 |

没有哪个环境是「没合」的；上面「没合进环境本体」的是 RoboCasa 的 numpy / mujoco / robosuite / lerobot 这一层，原因是它们要和 starvla 的 numpy 1.26.4、
robosuite 1.4.0（LIBERO 在用）同时存在，同一个 site-packages 里放不下。

## 等价检查

同一份输入，在旧环境和新环境各跑一遍，`scripts/env_check/compare.py` 逐数组、逐字节比（结果在 NAS：`$W/runs/affo33_env_check/{old,new}/`）。

| 检查 | 输入 | 结果 |
|---|---|---|
| starVLA 训练读数据 | AFFO-16 的配置，混合 `affo16_rc365_pretrain_8tasks`，种子 42，前 3 个 batch（每个 4 条），含 `dataset_statistics.json` | **逐字节一致**（72 个数组 + 统计文件）；旧环境自己跑两遍也一致 |
| 策略服务、训练入口 | `deployment/model_server/server_policy.py --help`；import `starVLA.training.train_starvla`、`build_framework`、`scripts/rc365/train_lora_launcher.py`、flash_attn、deepspeed | 新旧环境都能；torch 2.6.0+cu124、flash_attn 2.7.4.post1、deepspeed 0.16.9 |
| LIBERO-PRO 回放 | `runs/libero_pro/predicted_g1_hold_s10/libero_object_swap/task2_ep0.npz` 的动作，128 步 | **numpy 1.24.4（libero 版本）：逐字节一致**，两张图像、状态、位姿全部。**numpy 1.26.4：不一致**：`sim_state` 最大差 4.5e-7（90/110 个数不同）、`object_quat` 9.6e-7、`ee_pos` 3.6e-10，两个相机图像各有 127、3758 个像素值不同（最大差 26、48，总共 2536 万个）；成功与否、接触、抓取标志一致。旧环境自己跑两遍一致；旧环境加 numpy 1.26.4 的结果与新环境完全相同，所以原因就是 numpy 版本 |
| RoboCasa365 示范回放 | CoffeeSetupMug、OpenDrawer、TurnOffStove 各 2 条：每 40 步一帧 256×256 的 RGB、深度、分割，加 150 步开环动作回放的逐步仿真状态 | 全部一致，**除** TurnOffStove 第 0 条的动作回放状态：最大差 1.9e-4（9578/29747 个数）。这个任务在**旧环境里自己跑两遍就不一样**（最大差 4.1e-5），新环境自己两遍也不一样（3.6e-5），新旧之间 4.2e-5，三者同量级，所以不能算环境的差别（推断：灶台的某个量没固定种子，没查是哪个） |
| RoboCasa365 评测回合 | AFFO-16 评测（`affo16_eval_base_48000`）里 CoffeeSetupMug、PickPlaceCounterToCabinet 的条件 A、B、C 共 6 个回合，同样的种子；用评测自己的 `rc365_eval.run_episode`，固定动作代替策略，150 步 | **6 个全部逐字节一致**（回合记录、轨迹、终止状态）；6 个场景的指令、layout、style 和 AFFO-16 当时记下的一致 |
| RoboCasa365 视频解码 | OpenDrawer 第 0 条的 334 帧 | 一致（旧环境 av 18.1.1，新 12.3.0，哈希相同） |
| RoboCasa365 标签提取 | `rc365_extract.py` 取 3 个任务 × 两个 split × 前 3 条（`configs/env_check/rc365_extract_small.yaml`），2 个进程 | 18 个事件文件（除耗时）和 5 个物体表面文件**一致** |
| HOT3D demo | AFFO-11 的 `hot3d_contact_demo.py` 默认参数 | `maps.npz` 的 6 个数组、`summary.json` 逐字节一致；两张 PNG 文件字节不同，但**像素完全相同**（最大差 0） |
| `pytest` | 整个仓库 | 新环境 570 通过、1 跳过（`open3d` 哪个环境都没装），三种用法（无、`libero-pro`、`rc365`）结果一样。旧 `starvla` 环境加上同样的测试文件是 563 通过、2 跳过：少的 7 个是 `tests/hot3d/test_hot3d_reading.py`，旧 starvla 里没有 `hand_tracking_toolkit`；其余三个旧环境缺 pytest 要的包，收集阶段就报错 | |
| `ruff check` | 整个仓库 | 通过；测试里新加 7 个（`tests/env_check/`，测比较工具本身） |
| 旧环境没动 | 开始前后各做一次 `pip freeze`，4 个都 `cmp` 一致（sha256 前 12 位：starvla 8dca3db5190e，robocasa365 94ff6ee96fa9，libero 257d0b4e78d2，hot3d 05d06d22345b）；4 个 `conda-meta/history` 的时间没变 | 一致 |
| 建法可重复 | 用 `setup_project_env.sh` 从零在另一个前缀建一个环境 | `pip freeze` 和手工建的环境一致（没有版本不同，没有多或少的包），之后删掉了这个试验环境 |

没做的：GPU 上的任何东西（训练一个 step、策略服务加载检查点）：本段不用 GPU，之后要在队列里验证。

## 版本变化

- `libero` → 新：67 个包里 60 个相同，另 7 个：`jupytext` 1.19.6→1.19.7、`mdit-py-plugins` 0.6.1→0.7.0（跟着 jupytext）、`opencv-python` 4.11.0.86→`opencv-python-headless` 4.11.0.86（同一版本，环境里只能有一个 cv2）、`sympy` 1.14.0→1.13.1、`torch` 2.2.2(CPU)→2.6.0；`numpy` 在 `libero*` 里仍是 1.24.4。
- `hot3d` → 新：36 个包里 22 个相同；不同的：torch、scipy 1.13.1→1.15.3、matplotlib 3.9.2→3.10.9、opencv-headless 4.10.0.84→4.11.0.86、pillow 10.4.0→12.3.0、imageio、pytest、ruff 0.7.4→0.15.12、pyyaml、tqdm、typing_extensions、sympy、exceptiongroup。
- `robocasa365` → 新（`rc365` 用法）：见上表。

## 用法和复现

```bash
bash envs/server/setup_project_env.sh                 # 一次；conda 环境 + 两个环境外的目录
source envs/server/project_env.sh                     # 训练、策略服务、pytest、HOT3D
source envs/server/project_env.sh libero-pro          # LIBERO-PRO（libero：LIBERO 本体）；$LIBERO_PYTHON 同一个解释器
source envs/server/project_env.sh rc365               # RoboCasa365；$RC365_PYTHON 同一个解释器
```
`libero*` 和 `rc365` 改了模块搜索路径，一个 shell 只用其中一个。等价检查的命令在 `EXPERIMENTS.md` 第 15 节。

## 第二段（等放行）

把 `envs/server/*_env.sh` 和直接写了旧环境路径的脚本（`PY_ENV`、`/data/xinyizheng/envs/starvla` 等，17 处）改指向新环境，再跑一遍上面的检查。
旧环境先留着，删除要等项目负责人在 AFFO-33 上明确同意。
