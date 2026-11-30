# 本机仿真：在 MuJoCo 里看一次测试是怎么跑的

Mac 上只跑仿真（CPU），不跑模型。三条命令都在 MuJoCo 自己的窗口里实时显示：可以旋转视角、暂停，也可以用鼠标拖动物体。

## 准备（只做一次）

```bash
bash envs/local/setup_sim_env.sh     # conda 环境 affordance-vla-sim：MuJoCo 3.2.3、robosuite 1.4.0，版本和服务器一致
bash scripts/local/fetch_sim_data.sh # LIBERO-PRO（GitHub 固定提交 eafdb80）+ 扰动任务文件 + 服务器评测日志（去掉图像）
```

Mac 上只放仿真需要的东西，都在 git 忽略的目录里：

- `third_party/LIBERO-PRO`：约 650 MB，和服务器上的副本逐文件一致，可以用 `VERIFY=1` 核对；
- `runs/libero_pro/<运行>/`：每条日志约 36 kB；
- `runs/plan_following/<数据集>/offsets.json`：抓取点和放置点的偏移。

数据集、模型和完整日志都只在服务器的 NAS 上。

## 三条命令

```bash
bash scripts/local/sim.sh scene  --suite libero_object_swap --task 2 --episode 0
bash scripts/local/sim.sh grasp  --suite libero_object_swap --task 2 --object ketchup_1
bash scripts/local/sim.sh replay runs/libero_pro/predicted_g1_hold_s10/libero_object_swap/task2_ep0.npz
bash scripts/local/sim.sh list   runs/libero_pro/predicted_g1_hold_s10     # 列出可以回放的测试
```

- **scene**：打开指定任务集、任务、起始状态的场景，物理一直在跑。橙点是每个物体的抓取点，也就是示范里夹爪闭合时的位置，ORACLE 计划指向的就是这些点。
- **grasp**：用脚本控制器去抓指定物体。流程是：移到抓取点正上方 → 下降 → 闭合 → 抬起 → 移到放置点上方 → 放下 → 张开。橙点是抓取点，蓝点是放置点。最后报告两件事：抬起时有没有抓住，物体有没有进目标区域。这个控制器只读仿真里的真值，不看图像，用来观察仿真和计划点，不是策略。
- **replay**：把服务器上某次测试原样再跑一遍。用的是同一个任务文件、同一个起始状态、同一个随机种子和同一条指令；每一步执行的都是服务器上策略当时给出的动作。终端按步骤讲解，窗口里的橙点是策略当时拿到的计划接触点。最后和服务器的记录对比：成功与否、步数、末端轨迹偏差。

默认设置在 `configs/sim/local.yaml`。可以用 `--set` 改单项，例如：

- `--set viewer.realtime=0.5`：半速播放；
- `--set grasp.place=false`：只抓不放。

## 一次 LIBERO-PRO 测试的流程（replay 终端输出的就是这几段）

1. **任务**：任务集加任务编号，对应一个 BDDL 场景文件和它的目标判定，例如 `(in salad_dressing_1 basket_1_contain_region)`。

   - 位置扰动（`*_swap`）：把目标物体和另一个物体换了位置；
   - 任务扰动（`*_task`）：把指令和目标换成场景里的另一个物体。
2. **指令**：交给策略的那句话。任务扰动下，用的是扰动后任务文件里改过的说法。
3. **起始状态**：任务集预先记录的第 k 个初始状态，加上随机种子；先执行 10 步空动作，让物体落稳。
4. **闭环**：每次查询交给策略两样东西：

   - 两张相机图：第三人称和手腕视角，都旋转 180°，和训练时一样；
   - 指令；我们的方法还附带计划，也就是下一个夹爪事件、接触点和接近方向。

   策略一次返回 8 步动作（一个动作块），执行完再查询。用预测计划时，计划会一直保持到夹爪完成这次抓取或放下。
5. **结束**：满足以下任一条件就结束：

   - LIBERO 的目标判定成功；
   - 指令要的物体满足了目标；
   - 到了步数上限：Object 280 步，Spatial 220 步。

代码：

- 这套循环在 `affordance_vla/sim/episode.py`，服务器评测（`scripts/eval/rollout_libero_logged.py`）和本机回放用的是同一份；
- 讲解文字在 `affordance_vla/sim/narration.py`；
- 窗口在 `affordance_vla/sim/live_view.py`。

## 复现精度

已经核对过三条日志，涵盖成功和失败、有计划和没有计划，结果和步数都和服务器一致，末端轨迹偏差都在 0.5 mm 以内。不过 Mac 上的 MuJoCo 和服务器不保证逐位相同。如果某条回放和服务器结果不一致，终端会提示，以服务器记录为准。

## macOS 上的两点说明

- MuJoCo 的交互窗口要用 `mjpython` 启动，`scripts/local/sim.sh` 已经处理。
- robosuite 1.4 在 macOS 上做离屏渲染会创建隐藏窗口，这和 mjpython 冲突。本机工具改用 MuJoCo 自带的 CGL 上下文（`offscreen_without_windows`），不影响服务器。

## RoboCasa365（第 1 步的主线任务，AFFO-24）

Mac 上也能放 RoboCasa365 的**人工示范**：按保存的仿真状态逐帧回放，在 MuJoCo 窗口里画出交互标签。不跑任何模型；标签是仿真真值（ORACLE），不是预测。

```bash
bash envs/local/setup_sim_env.sh        # 项目在 Mac 上唯一的环境 affordance-vla-sim（成员 2026-11-30 定）；RoboCasa 不装进它
bash envs/local/setup_rc365_assets.sh   # robocasa 7bfc60c、robosuite 5ce6643 的源码 + 资产 + 3 个小包，放在 third_party/rc365
bash scripts/local/fetch_rc365_data.sh  # 8 个任务 pretrain 人工示范（0.8 GB），从官方链接直接下到 Mac
bash scripts/local/rc365.sh list-demos
bash scripts/local/rc365.sh demo --task TurnOffStove --episode 0 --labels
```

- **磁盘：** 资产 24.2 GB（下载 11 GB，解压后删 zip）+ 代码和小包 0.7 GB + 示范 0.8 GB，共约 25.6 GB（不含 `affordance-vla-sim` 本身）；脚本开始前要求剩余 ≥ 35 GB。大文件放在主 clone（`third_party/rc365`、`data/robocasa365`，git 忽略），任务 worktree 通过 `git-common-dir` 找到它们。
- **窗口：** `demo` 用 `mjpython`；`--labels` 画接触点（橙点）、闭合线（蓝）、接近方向（橙箭头）、碰后动向（绿箭头，由关节算；旋钮画紫色转轴 + 正负号）。终端分段讲解：接近、接触、关节动、成功。`--set viewer.realtime=0.5` 半速。
- **静态图：** `shot` 不开窗口，用 robosuite 自带的渲染（Mac 上是 GLFW，服务器上是软件渲染）把标签作为额外几何体加进场景，相机自动挑一个没被墙/柜子挡住的方向。
- **检查：** `check-render` 把渲染的同一状态和录制视频同帧比 PSNR（服务器 AFFO-10 是 34–36 dB）；`check-labels` 把 Mac 上算的标签和服务器 `extract_v1` 的记录逐字段比。
- **环境：** 在 `affordance-vla-sim`（Python 3.10、MuJoCo 3.2.3、numpy 1.24.4）里跑，robosuite 1.5.2 和 RoboCasa 1.0.1 的源码由 `rc365.sh` 用 `PYTHONPATH` 放在它前面，`sim.sh` 的 LIBERO 功能不受影响（已重放一条 LIBERO 日志核对：结果和步数与服务器一致，末端偏差 0.0 mm）。RoboCasa 导入时有两处检查（要求 MuJoCo 3.3.1、numpy 2.2.5）在 `affordance_vla/sim/rc365_compat.py` 里绕过，并用一个空的 h5py 占位。与服务器的包版本差异列表在 `third_party/rc365/freeze_vs_server.txt`。
- **和服务器的差别（实测）：** 标签的所有字段与服务器 `extract_v1` 一致到 1e-6，只有接触点（MuJoCo 接触位置的均值）最多差 1.5 mm（MuJoCo 3.2.3 对 3.3.1）；渲染与录像同帧的 PSNR 为 33–38 dB，和服务器的 34–36 dB 同量级。
- **还没有：** 策略回合的回放（`rollout`、`list`）、把服务器小结果拉到 Mac，属于 AFFO-25。
