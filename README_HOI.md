# SMHOI 使用说明

SMHOI 使用在线 Joint WM、Actor B 的 BPTT 和 Critic B+ 的 TD(λ) 学习 humanoid–Box motion imitation。数据由 Actor 与真实 MuJoCo 场景交互产生；复用原 `Trainer.run`、Replay 和三套 Adam，没有离线采集或 reference-PD 前置流程。

**真实训练闭环、保存续训和物理 Actor 播放已验证；full-train ready = false。** 与成功的 `SuperMimic-Reproduced/logs/hdmi_robot_only` 对比后，确认足底初态穿透完全相同，没有发现 reset 坐标叠加或原生 Robot 碰撞体回归；旧仓库训练 Actor 实测完成839个控制间隔。新增 Box 的手部接触仍须单独评估，历史物理 FAIL / `training_ready=false` 保留。见[仓库与 reset 对比](docs/hoi/force_contact/p7/validation_20261114/repo_comparison/REPORT.md)。

**已完成获批的 Critic 学习率对照。** 同样500步、134次Actor更新，Critic LR从2e-4改为2e-5后，loss峰值从109046降为14.856、末条从12894.8降为13.779；严格同配置续训至614步后末条26.782、峰值34.482。低学习率明显缓解这次运行的数值失稳，但真实Actor仍在39步后robot_failure，Box预测尚未优于零residual先验，不能据此认定策略改善或完整搬运成功。正式默认值未提升。见[最新实测报告与命令](docs/hoi/force_contact/p7/validation_20261114/critic_lr_comparison/REPORT.md)及[曲线](docs/hoi/force_contact/p7/validation_20261114/critic_lr_comparison/comparison.png)。

**不需要恢复 `humanoid-amp-ppo`。** 当前训练使用本仓库固定的资产/reference与已安装原生Robot。旧仓库仅承担历史转换来源角色，实际比较对象是SuperMimic-Reproduced。56项历史来源记录保留，运行时明确标为 `NOT_RECHECKED_AT_RUNTIME`；完整历史重审仍会报告缺失。当前运行资产、数组、物理参数、solver和checkpoint身份继续严格校验。19项入口/身份/信号保存恢复测试通过，64环境的17项物理身份与原基线全部一致。

## 环境与本地数据

使用已有 `.venv`，不需要安装或升级依赖。物理训练支持单进程单 CUDA GPU；实测机器为 RTX 4090 D 24 GB。

```bash
cd /home/han/pyx/SMHOI
env -u PYTHONPATH .venv/bin/python -c 'import torch, mujoco, mjlab; print(torch.__version__, mujoco.__version__, torch.cuda.is_available())'
sha256sum outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz
```

必要输入：

- `outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz`
- 同目录 `reference_manifest.json`
- NPZ SHA256：`f6ba446c16e71ab3cffb09ec015ca9a224305f6ac82d01f3631d4d5990a5b5d7`
- Profile：`refined-single-body`；840 帧、50 Hz，839 个控制间隔（16.78 s），m/s/rad、wxyz。

还需保留 `data/assets/hdmi_bread_box/asset_manifest_m6_5.json`、`outputs/hoi/contact_supervision/p6_closure/candidates/single_body.json` 和 `outputs/hoi/contact_supervision/contact_validation/calibration.json`。这些是当前实际使用的固定物理参数与calibration；旧仓库的转换源码、原始motion和旧审计JSON属于历史来源，不参与当前训练执行。重新转换或完整历史审计仍需要那些来源，普通训练和播放不需要恢复旧仓库。

**refined reference 是本地文件，Git 克隆不会自动提供。** 换机器时应从已批准的本地来源复制这两个文件并核对哈希；同时检查现有资产 manifest 引用的本地资产路径。缺失或身份不符会报错，不重新转换、不静默回退。Reference 用于 reset、目标和 reward；Replay 启动时为空；首次训练不需要 checkpoint。

## 手动 full train

[正式训练候选配置](configs/hoi/refined_full.sh) 已封装环境设置和完整参数，可以直接用一行命令启动：

```bash
bash configs/hoi/refined_full.sh hoi_refined_scratch_v1
```

原先的长命令只是显式列出了默认值，并不要求每次手工填写。脚本中的完整参数便于复核；与它配置相同的直接调用如下，保留相对 reference 路径写法以兼容同配置续训：

<!-- scratch-command: parsed by tests/hoi/test_readme_hoi.py -->
```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train \
  --run-name hoi_refined_scratch_v1 \
  --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz
```

这是尚未通过学习稳定性验收的候选配置；本轮没有启动正式长训练。命令简化不改变训练参数或已记录的验证结论。

运行目录必须不存在。默认 scratch，不加载旧权重。流程为：

1. 新建 WM/Actor/Critic、Adam、sampler 和空 Replay。WM residual 层零初始化，Actor 原 action 输出 gain 0.01。
2. Actor 在线采集。前 40 步只采集；之后要求至少 32 个有效八步窗口和 32 个 policy start。
3. 内部 WM-only 启动：50 次 WM update，每次 10 个 minibatch；期间持续 Actor 采集。
4. 自动进入持续 WM → Actor BPTT → Critic TD(λ) 交替更新。无需分阶段批准或外部 WM checkpoint。

这些参数验证了短时工程链路，尚未通过学习稳定性验收。`solver_iterations=50` 修复实测 64 环境在第 10 个控制步触及旧上限 10 的问题；求解容差、line-search 上限 20、dt=0.005、四子步、碰撞和所有 overflow 检查保持不变。提高迭代预算不消除 reference 初态穿透。

| 参数 | 含义 |
|---|---|
| 320000 iterations | 向量控制步，总物理 transitions 约 2048 万 |
| UTD 0.4 | 每控制步累计 0.4 次更新；每次 WM update 有 10 个 minibatch |
| Replay capacity 256 | 每环境 ring 行数；terminal state 另占一行 |
| Actor batch 256 / H32 | 已实测短跑；Critic 保持 5 epochs × 4 minibatches |
| 学习率 | 三套初始 2e-4，原 cosine schedule；γ=0.99、λ=0.95，compile 关闭 |
| Return sampler | 原 1 秒 bins；50% uniform、40% softmax、10% memory；理论 Gmax=18 |
| 扰动 | 动作噪声 std=0.1；观测/reset 噪声和 domain randomization 关闭 |

Robot reward 不变。Box sigmas `(0.2 m, 0.4 rad, 1 m/s, 2 rad/s)`，weights `(1,1,0.5,0.5)`；proximity `sigma_pos=0.05 m, beta_c=1, dt=0.02`，按准确 reached-reference 帧的原二值 intent gating。这些仍是初始实验值。实际 force/contact 仅作独立物理诊断，不进入 WM target 或 Actor reward。

### 为什么上游写 3 小时，这里估算约 8–9 天？

两者采用了不同的停止条件。上游示例的 `--schedule.max-hours 3` 是训练循环的时间预算，到时停止并保存，不代表跑完默认 320000 步或保证学会任务。上面的 HOI 候选命令没有时间上限，会尝试跑满 320000 个向量控制步。最新64环境/batch256/H32的交替更新阶段约0.44–0.45向量步/s，因此外推320000步约8–9天。这只是该实现、该配置的运行时间估计，既不是任务所需的已验证训练时长，也不是评估耗时。

若要像上游一样设置 3 小时训练预算，可以使用一个新的运行名：

```bash
bash configs/hoi/refined_full.sh hoi_refined_3h_v1 --schedule.max-hours 3
```

计时从训练循环 reset 后开始，每个日志边界检查一次；初始化、边界间隔和最终保存会使完整进程超过 3 小时。按最新短跑速度粗算，3 小时约为 4800 个向量控制步，不能据此保证收敛。续训该运行时也要重复 `--schedule.max-hours 3`；当前时间预算按每次调用重新计时。时间上限不改变原有按总步数计算的学习率衰减。

当前 HOI 与上游示例的执行配置也不同：

| 项目 | 上游 LAFAN1 示例 | 当前 HOI 候选 |
|---|---|---|
| 并行环境数 | 4096 | 64 |
| WM / Actor batch | 2048 / 4096 | 256 / 256 |
| WM / 想象步骤的训练编译 | 默认启用 | `compile=None`，eager 执行 |
| 训练热路径检查 | 原训练路径 | 增加逐参数梯度、权重和 Adam 状态等有限值检查 |
| 停止条件 | 3 小时时间预算或总步数先到 | 默认跑满 320000 步 |

环境数缩小 64 倍后，每个向量步采集的数据也少 64 倍；不能直接推断运行耗时变成 64 倍。保持 UTD=0.4、但使用不同 batch，意味着每条新数据对应的更新量也发生变化，详见[训练/数据比例对比](docs/hoi/force_contact/p7/validation_20261114/repo_comparison/REPORT.md)。

[实测日志](logs/hoi_validation_20261114/train_final_v4.log) 的 iteration 250 行中，50 步累计仿真约 3.1 s、WM 更新 17.4 s、Actor/Critic 更新 79.2 s；Actor/Critic 占这三项计时约 79.4%。因此当前主要耗时在学习更新。编译关闭以及热路径中的逐张量检查、GPU 到 CPU 同步都是需要测量优化的地方；现有日志没有分别量化它们的影响，不能承诺启用编译就能缩短到 3 小时。HOI 物理仿真仍使用捕获的 Warp graph，不能把训练编译关闭理解为仿真也没有 GPU 加速。

物理 Actor play 是独立步骤，示例最多播放 839 个控制间隔且不更新参数；“约 8–9 天”没有包括它。后续性能工作应先测量并优化 Actor/Critic 更新，再比较同硬件、同预算下的学习曲线与任务表现。

## 保存与同配置续训

`logs/运行名/` 保存：

- `config.json`、`identity.json`：完整配置、reference/资产/代码/依赖身份。
- `startup.json`、`updates.json`、`learning.jsonl`：阶段、Replay 条件、三套实际 Adam 次数、loss、梯度和显存。
- `prediction.jsonl`：在线 Replay 的 Robot/Box 一步、八步误差及零 residual 运动先验对照；属于拟合诊断，不是 held-out 验证。
- `reset_geometry.json`：原始 reference reset 的 signed distance；`reached_geometry.jsonl`：日志时刻真实 reached state 的 signed distance，未覆盖全部子步。
- `guard.json`、`physical_diagnostics.json`：solver 迭代分布、overflow 检查、独立 contact 统计。
- `checkpoints.jsonl`、`hoi_*.pt`：快照大小、保存耗时和完整状态。不会覆盖已有文件，也没有 `ckpt_latest.pt`。
- 异常时 `failure.txt`、`failure_context.json`、`failure_state.pt`：失败现场，不作为续训 checkpoint。

完整快照包含三个网络/Adam、启动阶段、iteration/UTD、Replay、sampler、仿真 workspace、history、episode identity 和 Python/NumPy/Torch/CUDA RNG。正式命令每 4000 步保存；最终**未来输出**为 `logs/hoi_refined_scratch_v1/hoi_0320000.pt`，本轮没有生成它。

以下 checkpoint 必须由你未来的正式运行产生：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train \
  --run-name hoi_refined_resume_v1 \
  --resume logs/hoi_refined_scratch_v1/hoi_0004000.pt \
  --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz
```

其余默认值与上述正式候选配置相同（包括 solver 50）。也可以 `bash configs/hoi/refined_full.sh 新运行名 --resume 完整快照路径`。改过参数必须原样重复；环境数、batch、horizon、总目标步数、时间上限、reward、solver、reference 路径表达等均属于严格 resume 契约。代码、Master Plan、物理资产和依赖身份也必须相同。仅输出目录/名称、resume 路径和 check-only 可不同；不兼容即报错，不自动迁移或回退 scratch。

已实测刚加载的完整状态逐位一致；**后续 GPU 物理轨迹不保证逐位复现**。同状态、同动作重复求解也会出现微小浮点差异，详见报告。已完成的 WM 启动不会重做。短验证配置带时间上限/不同快照频率，不能改成正式配置后直接 resume。

## 物理 Actor play

使用明确的、有 Actor 更新的完整 HOI checkpoint。下面的正式 checkpoint 路径是未来输出示例：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.play \
  --ckpt logs/hoi_refined_scratch_v1/hoi_0320000.pt \
  --output-dir logs/hoi_refined_policy_eval_v1 --max-steps 839 --headless
```

需要桌面窗口时设置 `MUJOCO_GL=glfw` 并使用 `--no-headless`。从 frame 0 reset 后只执行 Actor 动作，关闭观测/动作噪声，遇到失败/timeout/clip-end 结束。`policy_play.json` 保存 reward、Box 误差/速度、左右实际 contact、终止原因和 reached-state 穿透，以及冻结训练 WM 在这条新轨迹上的预测误差；播放不做任何 optimizer 更新。

**当前源码可加载的真实快照**为 `logs/hoi_validation_20261114/critic_lr2e5_resume_v11/hoi_0000614.pt`（E64/B256/H32、Critic LR2e-5、180次Actor更新）。将上方play命令的 `--ckpt` 替换为此路径，并选用新的输出目录即可。实测39步后robot_failure；350步快照则53步后失败，两次均未完成任务。614快照573个状态张量加载后逐位一致，但后续GPU物理续算存在浮点不确定性。

当前实验完整源码/Plan/config归档为 `logs/hoi_validation_20261114/source_critic_lr_v11.tar.gz`。早期64环境证据对应实现提交 `6799072`；上一轮512环境的164次Actor更新快照为 `logs/hoi_validation_20261114/data_ratio512_resume2_v9/hoi_0000575.pt`，实测42步后失败，对应源码/Plan归档为 `logs/hoi_validation_20261114/source_before_critic_lr_v10.tar.gz`。这些旧快照的源码身份已不同，不能绕过检查直接用当前实现加载。

零 Actor 更新的快照默认拒绝。`--allow-untrained-test-artifact` 只允许 tests 目录内最多 16 步接口测试。策略播放不同于下述 reference viewer；能播放、数值有限或到达末帧均不等于搬运成功，`task_success` 保持未判定。

## Reference viewer

无需 checkpoint，显示现有 reference，不推进物理：

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python scripts/hoi/replay_reference.py \
  --display-only --browser --port 8765 \
  --profile refined-single-body \
  --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz
```

使用终端打印的浏览器地址；远端可 SSH 转发 8765。少量 EGL 导出：

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python scripts/hoi/replay_reference.py \
  --display-only --headless --frames 0 406 460 839 --output-dir /tmp/smhoi_reference_frames
```

输出目录必须为新目录。参考逐帧显示没有 Actor，也不证明物理任务完成。

## 资源与验收边界

64 环境/batch256/H32 和 512 环境/batch512/H16 的有界运行均已完成三套真实更新、保存和同配置续训；后者仅是诊断对照，不提升为正式配置。本次低Critic LR的614步运行累计WM2300、Actor180、Critic3600次真实Adam更新；最终14232个有效八步Replay窗口通过边界审计。测量、完整配置、命令和失败证据见[最新验证报告](docs/hoi/force_contact/p7/validation_20261114/critic_lr_comparison/REPORT.md)。此前 2026-11-13 的 123 个测试只覆盖软件/零更新物理 smoke，本轮真实更新证据单独记录，不混用计数。

当前短跑测得完整 alternating 快照约 269 MB，80 个周期快照约 **21.5 GB**；建议为正式运行至少预留 **25–30 GB**。用户已清理磁盘，本轮实验后复查约 53 GiB 可用，满足该快照容量估计；仍需为其他写入预留余量。实测训练 GPU 峰值2464 MiB、进程 RAM 峰值约3.55 GiB；建议可用显存至少 4 GB、系统 RAM 至少 8 GB，并为长时间运行重新监控。eager 交替阶段约0.44–0.45向量步/s（64环境约28条物理transition/s），320000步粗估约8–9天；这是短跑外推，不是长期吞吐保证。

与成功的 `SuperMimic-Reproduced/logs/hdmi_robot_only` 对比后，已确认 frame0 足底 12.2 mm 与最大足底 24.7 mm 在旧仓库完全相同，并非 SMHOI 改动或环境平移重复叠加。旧训练 Actor 能跑完 839 个控制间隔；该初态穿透本身不构成长训禁用依据。新增手–Box reference 重叠最大 44.1 mm，属于独立的 reference/碰撞兼容风险，不能借 Robot-only 成功证明抓持可靠。

Critic学习率确实是重要因素：原2e-4配置在H32、H16和更多WM启动的对照中均出现十万量级loss；同配置改为2e-5后数值显著改善。续训后loss仍在增长，value尾部仍达约[-80.28,25.87]；真实Replay关节速度max15.16rad/s，想象H32末端max50.65rad/s。独立TD(lambda)递推、终止mask和Replay审计通过，没有发现公式错误；当前证据支持减缓自举反馈失稳，不能说明Joint WM/Actor长期学习问题全部解决。新物理episode中WM八步Box位置误差12.21mm，对照零residual先验2.76mm，仍是明确缺口。

512环境完整快照约608 MB，80份需48.7 GB，会消耗当前约53 GiB余量的大部分空间，尚不含其他日志和保留余量；该诊断配置不能直接替换成正式命令。64环境的25–30 GB容量估计仍适用。磁盘已不是这次短验证的阻塞，学习稳定性和真实策略表现仍需验收。

HOI调度器覆盖显式 `critic_lr` 的接口问题已修复。本次获批的[Critic单参数对照](docs/hoi/force_contact/p7/validation_20261114/CRITIC_LR_PROPOSAL.md)已完成；默认配置仍为三套初始2e-4，**原正式候选已实测失稳，不作为通过学习验收的长训建议**。没有执行[reference几何处置方案](docs/hoi/force_contact/p7/validation_20261114/RESET_GEOMETRY_DISPOSITION.md)，没有修改reference或碰撞资产。

复现本次短实验需要新运行名：

```bash
bash configs/hoi/critic_lr_validation.sh critic_lr2e5_manual_v1
```

严格同配置续训已有614快照：

```bash
bash configs/hoi/critic_lr_validation.sh critic_lr2e5_manual_resume_v1 \
  --resume logs/hoi_validation_20261114/critic_lr2e5_resume_v11/hoi_0000614.pt
```

该脚本保留max_hours0.22、checkpoint350及原total320000；不要更改它们后加载旧快照。更换环境数、batch、horizon或时间上限须另开scratch。这是诊断配置，尚未提升为正式默认值。

零更新构造检查：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train \
  --check-only --env.num-envs 2 --log-root tests/.artifacts/manual_checks --run-name construct_v1
```

TensorBoard：

```bash
env -u PYTHONPATH .venv/bin/tensorboard --logdir logs/hoi_refined_scratch_v1/tb --port 6006
```

唯一 [Master Plan](docs/hoi/force_contact/SMHOI_FORCE_AWARE_IMPLEMENTATION_PLAN.md) §1.1 记录原60分钟与追加20分钟GPU授权。主要入口为 `hoi/train.py`、`training_config.py`、`training.py`；调度仍在 `training/loop.py`，完整保存恢复在 `hoi/training_checkpoint.py`。原累计3493.679236秒保留；追加实验计费1171.520160秒（19.53/20分钟），合计4665.199397秒，追加剩余28.479840秒。计费包含进程导入、失败检查与CPU部分，未重置账本。没有继续启动新实验、正式长训或push。

SIGINT/SIGTERM只请求停止，原Trainer.run完成当前控制步及三套更新后保存完整checkpoint；实际信号测试和此次614步停止均已验证。不要用SIGKILL替代需要保存的正常停止。
