# SMHOI 使用说明

SMHOI 使用在线 Joint WM、Actor B 的 BPTT 和 Critic B+ 的 TD(λ) 学习 humanoid–Box imitation。Actor 与真实 MuJoCo 场景交互产生数据；调度、Replay 和三套 Adam 复用 SuperMimic，没有 reference-PD 或离线采集前置训练。

**本轮六小时预算内的训练与校验已结束：4096 环境版本可直接启动并严格续训，Robot/Object 联合跟踪尚未收敛。** 最终模型为 **7000 步、2584 次 Actor 更新**。两次固定评估从 frame0 分别运行 **839/839、769/839** 个控制间隔，Robot 根部平均误差 **0.753/0.645m**；旧 Robot-only 12k 模型在当前同一 HOI 场景中为 **839/839、0.0749m**。Robot 已有明显改善，但尚未达到旧版收敛精度。两次完整起点评估均没有实际手–Box 接触，Box 平均误差 **1.547/1.428m**，还未完成搬运。

累计 GPU 进程计费 **21507.785/21600 秒（5小时58分27.8秒）**，包含多个训练对照、失败编译、测试及评估；最终候选自身累计训练进程约 **2小时1分39秒**。本轮按预算结束，没有因某次完整轨迹回退而淘汰当前候选。交付参数、准确续训路径和后续重点如下。详见[最终报告](docs/hoi/force_contact/p7/autoresearch_20261114/REPORT.md)、[全部曲线](docs/hoi/force_contact/p7/autoresearch_20261114/originalrates_final.png)和[完整实验记录](docs/hoi/force_contact/p7/autoresearch_20261114/autoresearch.md)。

## 一行启动与参数

在仓库根目录运行，使用新的运行名：

<!-- scratch-command -->
```bash
bash configs/hoi/refined_full.sh hoi_refined_full_v3
```

[启动脚本](configs/hoi/refined_full.sh)封装以下完整配置。当前采用已实测的Actor/Critic同`2e-4`候选，方便继续大规模训练；Robot/HOI跟踪验收仍未通过，最终结论以上方状态为准。

| 项目 | 当前候选 |
|---|---|
| 并行环境 | 4096，单进程、单CUDA GPU |
| WM | batch2048，八步窗口，每次update有10个minibatch，LR2e-4 |
| Actor | batch4096，想象H16，LR2e-4 |
| Critic | LR2e-4，5epochs×4minibatches，γ0.99、λ0.95 |
| 在线启动 | 先采集40步；满足有效窗口条件后，200次WM-only update，再自动交替训练 |
| UTD | 每个向量控制步累计0.4次WM/策略更新 |
| Replay | 每环境256行，terminal state另占一行 |
| 采样 | 原return sampler；50%uniform、40%softmax、10%memory；Gmax18 |
| 扰动 | 动作噪声std0.1；观测/reset噪声和domain randomization关闭 |
| 编译 | WM与HOI想象路径均为`None`，保留eager；仿真仍使用Warp GPU graph |
| 物理 | refined-single-body；solver50；物理dt0.005，控制dt0.020 |
| 停止与保存 | 每次调用最多3小时或320000步先到；每5000步及正常停止时保存完整状态 |

初始Box reward保持原实验定义：sigmas `(0.2m, 0.4rad, 1m/s, 2rad/s)`，weights `(1,1,0.5,0.5)`；proximity `sigma_pos=0.05m, beta_c=1, dt=0.02`。Robot reward不变。真实force/contact用于独立诊断，不进入WM target或Actor reward。

运行目录必须不存在。scratch创建新网络、Adam、sampler和空Replay，不加载旧权重。WM启动在同一个在线训练流程内自动完成。

## 为什么原示例是3小时，旧HOI命令却估计要很多天？

`--schedule.max-hours 3` 是**停止预算**，不是保证收敛的时间，也不是跑完320000步的承诺。旧HOI命令只设置320000步，没有时间上限；当时64环境/batch256/H32约0.44–0.45向量步/s，外推约8–9天。那是训练总步数外推，不是评估耗时。

本页脚本已有3小时时间上限。目前4096环境候选约1.0向量步/s，即约4096条真实物理transition/s。按短跑速度估算，3小时约一万步；实际取决于初始化、更新、日志和保存。时间在日志边界检查，完整进程可能略超3小时。每次续训重新计算这次调用的3小时；cosine LR仍按320000总步数计算。

直接对比成功的 `SuperMimic-Reproduced/logs/hdmi_robot_only`：其配置实际为 `max_hours=None`，TensorBoard最后记录约1.016小时、12650步、5044次更新。它与LAFAN1 README的三小时示例、当前HOI任务是不同的实验，不能把它们当成同任务收敛时间。

| 项目 | 原Robot训练 | 当前HOI候选 |
|---|---|---|
| 环境 / WM batch / Actor batch | 4096 / 2048 / 4096 | 4096 / 2048 / 4096 |
| Replay每环境容量 | 1000行 | 256行；当前完整快照约3.32GB |
| Episode时间上限 | 20秒 | 16.8秒，覆盖当前完整reference |
| 想象长度 | 32 | 16，减少早期模型外推 |
| WM / Actor / Critic LR | 2e-4 / 2e-4 / 2e-4 | 2e-4 / 2e-4 / 2e-4 |
| 物理状态 | Robot71D | Robot+Box84D，增加support context |
| Actor observation / goal | 930 / 680 | 1080 / 830，增加Box历史与未来目标 |
| Critic输入 | 788 | 1015，增加Object误差、support、前一clean action |
| reward | Robot imitation | 保留Robot项，增加Box tracking和几何proximity |
| 噪声与随机化 | 原配置启用 | 保留动作噪声；其余关闭，使用当前固定物理profile |
| 训练数值检查 | 原路径 | 增加每个物理子步、梯度、参数和Adam状态检查 |
| 完整快照 | 网络、Adam等 | 还保存Replay、物理workspace、history和全部RNG等 |

原Robot末段每向量步sim/WM/policy计时约0.0207/0.0945/0.1625秒；当前HOI约0.08/0.36/0.51秒，仍有速度差距。本轮已通过合并有限值检查和复用FK计算，使512环境对照中的policy阶段耗时降低约40%；没有删除检查或更改reward。

当前return采样还存在需要实测判断的分布差异：4147步快照中，前50帧仅占Replay transition的0.65%，最后区间占11.06%；下一次reset分配给这两个区间的概率分别约2.99%和27.76%。自然末尾的累计回报较短，原return sampler会偏向该低回报区间。所有参考帧仍有覆盖；这不是已确立的失败原因，也不能仅凭此改称训练成功。见[采样诊断](docs/hoi/force_contact/p7/autoresearch_20261114/sampling_4147.json)。

### Robot tracking 和旧版是否接近？

**已有改善，仍未达到旧版收敛精度。** 以下旧 Robot Actor 都是在当前 HOI 的 Box、support、refined reference 和物理设置中评估，使用实际观测的 Robot930/goal680 切片；不做优化或权重迁移。旧 Actor 仍能跟踪，说明新增场景并没有使旧能力必然失效。

| 模型 | 已执行 / 完整839间隔 | 根部平均位置误差 | tracked body平均位置误差 | 仅Robot累计reward（含正则） |
|---|---:|---:|---:|---:|
| 旧 Robot-only 4k（1584次Actor更新） | 839 / 839 | 0.505m | 0.559m | 55.63 |
| 旧 Robot-only 12k | 839 / 839 | 0.0749m | 0.0854m | 79.10 |
| 当前 HOI 7000（2584次Actor更新） | 839 / 839 | 0.753m | 0.768m | 51.27 |
| 同一7000模型复测 | 769 / 839 | 0.645m | 0.671m | 43.28 |

均值覆盖各自实际执行长度，短失败轨迹不能单凭均值判优。当前更接近旧版早期阶段，还不能称为同等精度。旧12k Actor 的Box末端误差仍为2.852m，因此旧Robot成功也不等于HOI成功。见[旧12k对照](docs/hoi/force_contact/p7/autoresearch_20261114/original_robot_in_hoi_v2.json)、[旧4k对照](docs/hoi/force_contact/p7/autoresearch_20261114/original_robot4k_in_hoi_summary.json)、[当前Robot测量](docs/hoi/force_contact/p7/autoresearch_20261114/robot_tracking_originalrates_final.json)及[复测](docs/hoi/force_contact/p7/autoresearch_20261114/robot_tracking_originalrates_final_repeat.json)。

原学习率候选1000/2000/4000/4500/6000/7000步的frame0存活为56/55/297/247/702/839，7000步复测769；中途回退没有触发保守停训。相同前247间隔的位置误差为4000/4500/6000/7000步的1.805/1.672/0.281/0.182m，支持实际位置跟踪也在改善。这是事后对齐诊断，完整轨迹和失败仍全部报告。当前完整轨迹根部姿态平均误差约1.56rad，仍有转向和全局位置偏离。见[同区间比较](docs/hoi/force_contact/p7/autoresearch_20261114/common_prefix_final.json)、[实际轨迹图](docs/hoi/force_contact/p7/autoresearch_20261114/tracking_signal_final.png)。

两次7000步评估的其余六个起点均到达末帧；首次frame200/350/430/490的Box平均误差为2.130/0.803/0.544/0.496m。从frame490直接初始化时，59个参考接触间隔都有至少一只手测得接触；从frame0运行却在290个参考接触间隔均没有接触。**当前突出缺口是从完整动作接上正确到位、接触和物体运动；区域接触不能代替连续搬运。**

历史低学习率`2e-5`组在同2184次Actor更新时，frame0仅76步；uniform采样和加大噪声的短期对照没有明确优势，未成为默认。当前保留Actor/Critic均`2e-4`的候选。原Robot日志末端约5044次Actor更新，而当前只有2584次，且H16、Replay和联合模型不同；六小时实验总额不能等同于一个模型训练六小时。

### 是否只是reward权重问题？

权重和反馈平衡值得试验，但目前未确诊单一原因。Robot原有六项正奖励每步总上限0.10，Box上限0.06，proximity上限0.02；全局Robot位置项单独上限只有0.01。4500步模型前247间隔中Box基本静止，Box项14.806占总reward24.394的约60.7%，proximity为0。静态Box得分不能代表搬运进步，也不支持把早期Robot失败一概归因于contact太强。

7000步完整轨迹的Robot正项52.249、正则−0.978、Box项27.265、proximity约0；主要仍未把手送到Box。原有位置reward在远离参考后呈指数衰减。冻结梯度诊断还发现Critic末端反馈较强，6000步一个批次中全局位置梯度范数0.0109、Critic末端1.669；这是局部诊断，不能直接当成最佳新权重或算法错误的证明。若调整奖励，应同时保持Actor目标与Critic TD reward一致，通过同条件训练对照看Robot位置/姿态和Box轨迹能否一起改善。本轮没有修改reward、TD目标、reference或物理阈值。见[实际奖励拆分](docs/hoi/force_contact/p7/autoresearch_20261114/reward_balance_originalrates_final.json)和[实验记录](docs/hoi/force_contact/p7/autoresearch_20261114/autoresearch.md)。

当前2584次Actor更新中Critic loss峰值9.173、末值0.540，没有持续失控；最终value/TD target均值7.553/7.534。frame0冻结Critic初始估值13.873，两次实际折扣回报13.510/13.508。Critic稳定有利于继续训练，但不能替代物理效果验收。采集/训练历史的实际4096环境观测核对中，Robot930逐位相同、Object150最大差9.54e-7；尚无证据把问题归为坐标重复叠加或当前历史接口失配。

### 为什么仍然使用 compile=None？

它是本轮经过试验后的执行选择，不是HOI算法的必要条件。尝试动态batch的HOI编译时，reward内核启动报CUDA错误，未能完成一致性比较。单独WM编译则可以运行：真实batch2048、八步loss/backward稳态约0.0277秒，eager约0.0798秒；但部分梯度最大差异2.77e-4，未通过预设的`atol=rtol=2e-5`门槛。

这些小的浮点差异并不证明编译训练无效；本轮没有将未通过该门槛的路径提升为默认。失败记录、具体差异和耗时均保留在[编译报告](docs/hoi/force_contact/p7/autoresearch_20261114/wm_compile_real_v2.json)。`compile=None`也不代表使用CPU训练：网络计算和物理仿真仍在CUDA上。

长命令只是把配置、审计路径和环境设置全部展开。脚本已隐藏日常不需要手填的参数：`PYTHONPATH`用于避免旧仓库路径干扰，`OMP_NUM_THREADS=1`固定CPU线程设置，`MUJOCO_GL=egl`用于无窗口环境；它们不是额外学习阶段。

## 保存与严格续训

训练结束或收到SIGINT/SIGTERM时，会完成当前控制/更新间隔并保存。不要使用SIGKILL替代需要保存的正常停止。

每个完整快照包含三个网络/Adam、iteration/UTD、启动阶段、Replay、sampler、仿真workspace、history、episode identity和Python/NumPy/Torch/CUDA RNG。文件为 `hoi_七位步数.pt`，不会覆盖旧文件，也不自动寻找“latest”。

下面示例要求第一次运行已经生成相应快照：

<!-- resume-command -->
```bash
bash configs/hoi/refined_full.sh hoi_refined_full_v3_resume1 \
  --resume logs/hoi_refined_full_v3/hoi_0005000.pt
```

将路径替换成明确存在的完整快照。新输出目录名可以改变；环境数、batch、H、学习率、总步数、时间上限、reward、solver、reference路径表达及源码/依赖身份必须与原运行一致。不兼容会报错，不静默迁移或回退scratch。改变学习配置的试验从scratch开始。

本轮最终快照已实测保存和逐位恢复，以下命令可直接从 **7000步/2584次Actor更新** 继续，无需重新scratch；脚本与该快照的全部严格配置字段已核对一致：

```bash
bash configs/hoi/refined_full.sh hoi_refined_full_v3_continue2 \
  --resume logs/hoi_autoresearch_20261114/originalrates4096_h16_final/hoi_0007000.pt
```

当前快照SHA256：`b755098ba33465d29a8beff125d3cfbabcf6a99614a3c6e93701df633cbbd993`。2026-11-15按用户要求将保存间隔从1000改为5000，直接更新原7000步文件中的`config.schedule.checkpoint_interval`，不保留额外checkpoint副本。全部573个状态张量、训练计数、RNG和其他元数据均未变，源码身份与严格恢复检查保持原样。历史评估中的`a9c61a…`是修改保存元数据前的文件哈希；模型没有重新训练。见[修改核对记录](docs/hoi/force_contact/p7/checkpoint_interval_20261115/migration_7000.json)。

用户后来已停止一次续训，并选择放弃使用其7529步进度，从上述7000步重新继续；`continue2`是新的输出目录名。这里的5000指**累计iteration的整倍数**：从7000继续时，在10000、15000、20000……周期保存；Ctrl+C、SIGTERM或达到时间预算的正常停止仍额外保存。这不会改变每50步记录日志的频率。未自动启动新训练。

未经此次设置更新的其他旧快照仍可能保留1000等间隔；恢复时需匹配它们的配置。历史`2e-5`快照与新脚本学习率也不同，不能直接用新默认参数续训。

刚加载的完整状态可以逐位校验；后续GPU物理演算不保证逐位复现。GPU归约的细小差异可能随接触动力学放大，不能把“状态恢复一致”解释成“后续轨迹逐位相同”。

## 物理策略评估

用户后续3小时训练已正常结束，最新完整快照为`logs/hoi_refined_full_v3_continue/hoi_0018350.pt`（18350步，Actor更新7124次）。以下播放命令使用该最新模型；前文7000步的评估结果仍属于历史模型，不能直接用于描述18350步的效果。

**在带桌面的终端打开MuJoCo窗口播放：**

```bash
bash configs/hoi/play_policy.sh logs/hoi_refined_full_v3_continue/hoi_0018350.pt
```

[窗口播放脚本](configs/hoi/play_policy.sh)会先检查GLFW窗口，再从frame0执行训练后的Actor，最多839个控制间隔（参考时长16.78秒）；失败或到达末帧后自动关闭。每次自动创建`logs/hoi_policy_play/时间戳_进程号/`，可反复执行，不需要手动换输出目录。结果写入该目录的`policy_play.json`，不进行训练或optimizer更新。可在脚本命令末尾加`--output-dir 新目录`指定位置。

**GLX窗口失败的本机修复：** `.venv/bin/python`指向Conda Python，其旧`libstdc++.so.6`缺少Mesa/LLVM20所需的`GLIBCXX_3.4.30`，导致`libGLX_mesa.so.0`加载失败，表现为`No GLXFBConfigs returned`。脚本仅在播放进程中设置`LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6`，保留原Conda安装和训练源码。已实测Intel/Mesa硬件窗口创建成功，最终policy实际播放839步后正常`clip_end`；CUDA物理与推理仍使用4090D。直接运行Python命令时也需要这一环境变量。足底12.236mm重叠提示是独立物理诊断，不是窗口失败原因。见[修复验证](docs/hoi/force_contact/p7/playback_glx_20261115/REPORT.md)。

**不打开窗口，只运行物理评估并保存结果：**

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.play \
  --ckpt logs/hoi_refined_full_v3_continue/hoi_0018350.pt \
  --output-dir logs/hoi_policy_eval_18350 --max-steps 839 --headless
```

窗口播放请使用上面的脚本；只改`MUJOCO_GL=glfw`不足以解决本机Conda与Mesa的C++运行库冲突。播放关闭动作/观测噪声，输出记录reward、Box误差、接触、终止原因和冻结WM预测。

固定起点评估：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py \
  --checkpoint logs/hoi_refined_full_v3_continue/hoi_0018350.pt \
  --output logs/hoi_fixed_eval_18350 \
  --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt --value-calibration
```

固定起点为`0,200,350,430,490,650,800`，固定seed2026。只有frame0属于完整任务评估；其余是从参考状态开始的区域诊断。固定轨迹从未用于拟合，但反复用于候选选择，属于验证集。新策略自己的物理轨迹也单独报告冻结WM误差。走到末帧、接触分类准确率高或loss有限，都不单独构成搬运成功。

对上述保存的真实轨迹补充Robot tracking误差（仅CPU计算，不重新训练或仿真）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/measure_robot_tracking.py \
  --evaluation logs/hoi_fixed_eval_18350/evaluation.json \
  --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz \
  --output logs/hoi_fixed_eval_18350/robot_tracking.json
```

报告根部位置/姿态、tracked body位置、关节角RMSE，保留所有起点和失败轨迹。不同策略存活时长不同，不能仅用全episode平均误差排序；另列前20步作为事后补充诊断。该计算在两组共42个真实到达状态上与MuJoCo原生FK核对，最大位置差3.95e-7m。旧平衡学习率6000步候选的frame0根部误差均值0.158m，末段最大0.645m，仍有明确Robot tracking失败。

最终7000步冻结动作响应诊断：恢复相同4096环境状态，重复基线并对14个手臂关节施加±0.05动作扰动，逐步匹配输入噪声；不做优化。8步后3934个环境未跨reset，375个接触且响应可测样本的真实Box响应3.601mm、WM响应误差3.222mm、方向余弦0.396，略好于零响应基线但仍较弱。Robot关节响应方向余弦0.977、手臂0.984。不同checkpoint的物理初态分布不同，不能把这些样本直接当成同数据跨模型比较。固定旧轨迹的Box八步预测也没有一致改善，全部起点误差在[最终报告](docs/hoi/force_contact/p7/autoresearch_20261114/REPORT.md)列出。见[动作响应记录](docs/hoi/force_contact/p7/autoresearch_20261114/action_originalrates_final.json)。

## 输入与reset边界

使用现有`.venv`，无需安装或升级依赖。需要本地：

- `outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz`及同目录`reference_manifest.json`。
- NPZ SHA256：`f6ba446c16e71ab3cffb09ec015ca9a224305f6ac82d01f3631d4d5990a5b5d7`。
- `data/assets/hdmi_bread_box/asset_manifest_m6_5.json`、`outputs/hoi/contact_supervision/p6_closure/candidates/single_body.json`、`outputs/hoi/contact_supervision/contact_validation/calibration.json`及manifest引用的当前资产。

Reference为840帧、50Hz，单位m/s/rad、四元数wxyz。上述本地reference没有自动随Git克隆提供；换机器需复制并核对哈希。它用于reset、goal和reward，Replay初始为空。

**不需要恢复 `humanoid-amp-ppo`。** 它是历史转换/审计来源；当前训练直接对比 `SuperMimic-Reproduced`，并校验实际Box、reference、原生Robot和物理参数。历史记录保留，运行时不强制重审旧源码。

两仓库足底初态穿透一致：frame0约12.2mm、最大约24.7mm，未发现坐标重复叠加。新增手–Box重叠最大44.1mm仍是独立风险。本轮没有修改reference或碰撞资产，也没有靠放宽评估阈值消除这些记录。见[reset与仓库对比](docs/hoi/force_contact/p7/validation_20261114/repo_comparison/REPORT.md)。

零更新构造检查：

<!-- check-command -->
```bash
bash configs/hoi/refined_full.sh construct_v3 \
  --check-only --env.num-envs 2 --log-root tests/.artifacts/manual_checks
```

仅查看reference、不推进物理：

```bash
env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python scripts/hoi/replay_reference.py \
  --display-only --browser --port 8765 --profile refined-single-body \
  --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz
```

## 资源、日志和证据

当前机器为RTX4090D 24GB。4096环境候选峰值GPU总占用约16GiB、进程RAM约6.5GiB；完整快照约3.32GB、保存约2.6秒。按目前吞吐，三小时约一万步；当前每5000步保存通常约两份周期快照加最终快照，建议预留约15GB及额外余量。此前每1000步保存约需40GB；更长的持续续训按每份3.32GB累加。不能将旧64环境约269MB/份的估计套用到4096环境。

`logs/运行名/`包含配置/身份、`learning.jsonl`（每次真实更新的loss与value/target尾部）、`prediction.jsonl`（在线拟合误差）、solver/接触诊断、完整checkpoint和保存耗时。异常现场单独保存，失败现场不是可续训checkpoint。

```bash
env -u PYTHONPATH .venv/bin/tensorboard --logdir logs/hoi_refined_full_v3/tb --port 6006
```

测试证据包括真实GPU生命周期23项、README配置/构造3项通过。最终7000步快照的573个状态张量（3322898152字节）逐位恢复一致，978874个有效八步Replay窗口、1043607条transition以及全部Adam计数审计通过。相同恢复状态的后续GPU物理轨迹存在差异，不保证逐位复现。见[最终恢复记录](docs/hoi/force_contact/p7/autoresearch_20261114/resume_originalrates_final.json)、[Replay审计](docs/hoi/force_contact/p7/autoresearch_20261114/replay_originalrates_final.json)和[参数一致性](docs/hoi/force_contact/p7/autoresearch_20261114/readme_contract_final.json)。

**历史7000步＋当前续训的合并TensorBoard：<http://127.0.0.1:6007/>。** `logs/hoi_final_v3_tensorboard`通过事件文件符号链接汇集`originalrates4096_h16`及其`resume1/resume2/final`四段历史日志，并接入当前`hoi_refined_full_v3_continue`的新续训事件（PID1715451，保存间隔5000）。显示为同一个run、同一张policy曲线，早期记录从550步开始，跨过7000继续实时追加。所有标量的step已检查严格递增；已放弃的7529步分支和其他参数对照未接入。

打开Scalars，横轴选 **Step**，搜索`policy/`即可同时看到历史和当前训练。服务每10秒重载；保留此面板即可，无需在两个端口间切换。原始事件文件没有复制或改写。

服务关闭后，可在仓库根目录重新启动（若6007已有本服务，直接打开页面即可）：

```bash
env -u PYTHONPATH CUDA_VISIBLE_DEVICES='' .venv/bin/tensorboard \
  --logdir logs/hoi_final_v3_tensorboard --host 127.0.0.1 --port 6007
```

当前用户实际复用了`hoi_refined_full_v3_continue`运行名，6008只显示本次7000之后的训练；**要看完整前后曲线使用6007**。若以后使用新的`continue2`运行名，其日志会写到`logs/hoi_refined_full_v3_continue2/tb`，需将该次新事件文件加入合并视图，或单独查看：

```bash
env -u PYTHONPATH CUDA_VISIBLE_DEVICES='' .venv/bin/tensorboard \
  --logdir logs/hoi_refined_full_v3_continue2/tb --host 127.0.0.1 --port 6009
```

6006仍保留全部历史实验。当前用户已自行启动新的续训，6007会跟随对应事件文件增长；TensorBoard本身只读日志，不启动、暂停或调整训练。后续重点仍是全局位置/转向精度、到位后的连续接触和动作到Box响应。


### TensorBoard重点观察什么？

优先看几百到上千步的趋势，同时保留原始曲线，避免只看单个峰值。以下名称来自当前实际事件日志：

| 重点 | 实际指标 | 如何判断 |
|---|---|---|
| 真实训练回报与时长 | `train/episode_norm_return`、`train/episode_len` | 通常希望一起改善；return采样起点和episode剩余长度变化会影响均值，不等同于固定frame0完整任务效果 |
| Robot跟踪反馈 | `policy/imag_r/motion_global_root_pos`、`policy/imag_r/motion_global_root_ori`、`policy/imag_r/motion_body_pos` | 希望提高；这是WM想象轨迹上的reward，不是真实Robot位置误差 |
| Box跟踪反馈 | `policy/imag_r/box_pos`、`policy/imag_r/box_ori`、`policy/imag_r/box_error/position_m2` | reward希望提高、平方误差希望下降；单位m²，不可当作m；`proximity_raw_on_mean`反映想象中的接近程度，不是真实接触 |
| Critic稳定性 | `policy/critic_loss`、`policy/critic_value_mean`、`policy/critic_target_mean`，以及各自`_min/_max` | 关注持续量级增长、value与target长期拉开；单次loss尖峰不能单独判崩溃。TensorBoard尾部值是日志区间内逐update极值的平均，逐update完整尾部见learning.jsonl |
| WM对Box的预测 | `prediction/learned/8step/box_position_m`、`prediction/learned/8step/box_orientation_rad`，对比同名`prediction/zero_residual_prior/...` | 希望长期低于prior，不能只看总WM loss。这是在线Replay抽样32个窗口的拟合诊断，容易波动，不是固定验证集 |
| WM对Robot与整体预测 | `prediction/learned/8step/robot_normalized_mse`、`wm/weighted_component_mean_kstep` | 通常希望下降；更难的新状态进入Replay时短期升高并不一定代表训练变坏 |

辅助看`replay/robot_failure`与`replay/clip_end`，它们是当前Replay保留的计数，不能当成全任务失败率/成功率。`policy/imag_survival_H`接近1只说明想象的16步容易存活，不代表真实839步完成。不要单凭term_acc、imag_objective或proximity得分宣告搬运成功。

例：已停止的续训在7450步记录Critic loss约0.472、value/target均值7.659/7.644，Box八步位置预测约7.86mm、prior约10.26mm；当时未见数值发散，但这些数据不能证明真实Box tracking已经完成。是否完成仍需同一固定起点的物理评估：Robot根部/身体位置和朝向、Box轨迹、实际接触与搬运全过程。保存间隔改5000不会自动添加或触发这些评估。

[唯一Master Plan](docs/hoi/force_contact/SMHOI_FORCE_AWARE_IMPLEMENTATION_PLAN.md)记录追加21600秒累计GPU进程预算。新账本为`logs/hoi_autoresearch_20261114/autoresearch.jsonl`，旧4665.199397秒账本保留。[最终账本](docs/hoi/force_contact/p7/autoresearch_20261114/autoresearch.jsonl)和[预算汇总](docs/hoi/force_contact/p7/autoresearch_20261114/budget_final.json)已归档。编译、失败试验、GPU测试和评估均按整个子进程生命周期计费；GPU试验不重叠。每组验证后的修改本地commit，没有push。

历史低Critic LR结果及源码归档说明见[前轮报告](docs/hoi/force_contact/p7/validation_20261114/critic_lr_comparison/REPORT.md)。旧快照若源码身份不同，需要对应源码归档，不能绕过当前检查加载。
