# SMHOI 使用说明

SMHOI 使用在线 Joint WM、Actor B 的 BPTT 和 Critic B+ 的 TD(λ) 学习 humanoid–Box imitation。Actor 与真实 MuJoCo 场景交互产生数据；调度、Replay 和三套 Adam 复用 SuperMimic，没有 reference-PD 或离线采集前置训练。

**当前状态：获批的额外 6 小时实验仍在进行，4096 环境配置正在长跑验收，尚未宣布 full-train ready。** 已完成大规模真实更新、完整保存、严格续训和固定物理评估；完整搬运尚未证明。最终验收结论将在本页更新。连续记录见[实验记录](docs/hoi/force_contact/p7/autoresearch_20261114/autoresearch.md)。

历史平衡学习率组使用 Actor/Critic 同为 `2e-5`。1000/2000/4000/6000步的frame0存活为62/66/77/76步，回报7.45/8.46/9.88/9.52。frame490存活为349/349/349/101步，Box平均跟踪误差为0.456/0.178/0.553/0.509m；后期区域退化同样保留。6000步没有带来持续改善，仍不能认定最终稳定。uniform采样对照在相同584次Actor更新时，frame0也仅66步，暂未表现出明确优势，尚未提升为默认。区域走到末帧不等于完成搬运。见[完整曲线](docs/hoi/force_contact/p7/autoresearch_20261114/balanced_6000.png)。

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
| 停止与保存 | 每次调用最多3小时或320000步先到；每1000步及正常停止时保存完整状态 |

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

### Robot tracking 是否已经学好了？

尚未。当前HOI平衡学习率候选从frame0开始，4000/6000步快照分别在77/76个控制间隔触发`robot_failure`，完整动作有839个间隔；失败前没有手–Box接触。不能把这些早期失败全部归因于搬运接触难度。

为隔离物理场景和学习过程，直接加载原仓库`hdmi_robot_only/ckpt_0012000.pt`的Robot Actor，通过当前HOI实际采集接口的Robot930历史/Robot680目标切片运行，保留当前refined reference、Box、support、碰撞、solver和终止阈值，关闭评估噪声，不做优化或权重迁移。两次实际播放都完成839步。补充测量中Robot reward累计79.097，对照原场景79.017；根部位置平均误差0.0749m，tracked body位置平均误差0.0854m。说明当前场景与接口支持原有Robot tracking，但不证明新联合训练已学会。最终Box位置误差2.852m，仅5个区间有测得手–Box接触，**不是HOI搬运成功**。见[原Actor在HOI场景的完整记录](docs/hoi/force_contact/p7/autoresearch_20261114/original_robot_in_hoi_v2.json)。

学习量也尚未匹配：原训练日志末端约5044次Actor更新；历史低学习率HOI组6000步评估只有2184次，而且该组Actor/Critic学习率均为原来的十分之一、想象长度由32减至16，额外实验预算还分给了多个scratch对照。因此既不能用累计实验小时数代替单个模型训练量，也不能保证延长训练必然修复。当前排查重点是联合学习的样本效率与优化反馈，包含新增WM/Object目标/Critic输入的影响；尚未确诊单一根因。

动作噪声0.2的uniform对照在相同584次Actor更新时，七起点存活为[67,65,34,33,96,45,39]；没有明确物理改善，未提升为默认。随后从scratch启动Actor/Critic均为原版`2e-4`的对照，其余保持平衡学习率候选配置。它已训练至4500步，正在严格续训至下一检查点；没有迁移原Robot权重。

后续隔离对照：原Robot的4000步快照（1584次Actor更新）在当前HOI场景也完成839步，但Robot reward仅55.63，根部平均误差0.505m、tracked body平均误差0.559m。它仍有明显漂移，不能只用存活判定tracking收敛。新原学习率对照已达到4500步/1584次Actor更新。1000/2000/4000/4500步的frame0存活分别为56/55/297/247步，回报6.58/4.75/28.48/24.39。4000/4500步的根部平均位置误差却为2.30/1.68m，存在严重漂移；不同episode时长下的均值不能单独排序。4500步七起点存活为[247,536,489,372,349,189,39]，其中200/350/430/490区域的Box平均误差约1.895/1.241/0.714/0.623m。存活改善不等于Robot tracking或搬运完成。见[全部固定评估](docs/hoi/force_contact/p7/autoresearch_20261114/evaluations/index.json)和[本组曲线](docs/hoi/force_contact/p7/autoresearch_20261114/originalrates_4500.png)。

原学习率组进一步到6000步/2184次Actor更新：七起点存活[702,639,489,409,349,189,39]，frame0回报57.60，根部平均误差0.996m、Box平均误差1.293m，仍失败。其余区域走到末帧也不代表搬运成功。相同更新次数下的存活明显强于旧低学习率组，但尚不能宣布Robot/HOI跟踪完成；当前保留它作为继续训练的候选。把4000/4500/6000步模型放在相同的前247个控制间隔上比较，anchor平均位置误差为1.805/1.672/0.281m，说明前段位置跟踪也有改善。该共同前缀由三条已记录轨迹的最短长度决定，是事后补充诊断；完整失败轨迹仍全部报告，不能代替全任务验收。见[对齐比较](docs/hoi/force_contact/p7/autoresearch_20261114/common_prefix_6000.json)和[实际轨迹](docs/hoi/force_contact/p7/autoresearch_20261114/tracking_signal_6000.png)。

冻结6000步平衡学习率模型、seed2026、取256个Replay起点，对原生产Actor目标做零更新梯度分解：Robot tracking/regularization/Box/proximity/Critic末端价值的原始梯度范数约1.339/3.557/0.186/0.032/12.023，总梯度与Robot tracking方向余弦0.054，与Critic末端梯度0.946。这提示value反馈可能主导Actor优化；只是单批次、裁剪与Adam之前的诊断，不是已确诊根因，不是新通过标准。分量梯度之和相对误差2.49e-4也如实记录。模型权重未变，无物理步和optimizer更新。见[梯度诊断](docs/hoi/force_contact/p7/autoresearch_20261114/gradient_balanced_6000_v1.json)。

实际frame0轨迹进一步显示：4000/4500步模型会在维持高度的同时向参考范围外漂移，随后跌倒。按原有`σ=0.3m`的全局anchor位置奖励计算，约66.0%/59.9%的已执行状态只得到最大位置奖励的万分之一以下。该计算及其空间导数与生产reward/autograd核对，最大差约9.32e-10/5.59e-9。它说明漂移后的直接位置纠正信号很弱；这是所有原Robot/HOI共有的奖励形式，不能单凭它解释两种训练的差异，也没有据此修改奖励。见[真实轨迹与奖励信号](docs/hoi/force_contact/p7/autoresearch_20261114/tracking_signal_4500.png)。

针对奖励平衡，直接在4500步固定物理轨迹上重算原生产reward，七起点最大标量差2.98e-8：frame0的247步中Robot正项10.675、正则惩罚−1.086、Box tracking14.806、proximity为0，总回报24.394。此段没有参考接触，Box基本静止，因而留在原地也获得接近满分的Box项（每步0.05994，上限0.06）。它约占总回报60.7%，而全局Robot位置项累计仅0.644。不能把这些静态物体得分解释为搬运或Robot tracking进步；物体奖励是否通过存活/价值反馈影响学习仍需因果对照。当前没有据此改权重或TD目标。全七起点分项见[奖励拆分](docs/hoi/force_contact/p7/autoresearch_20261114/reward_balance_originalrates_4500.json)。

新增可选`--value-calibration`仅测量冻结Critic与真实无噪声轨迹的折扣回报差，不更改训练TD目标或原评估指标。原学习率2000/4000/4500步的frame0初始估值/实际折扣回报为8.29/3.79、12.24/10.77、12.85/10.57；4500步全失败轨迹上的平均高估约3.34。

梯度诊断v2补充保存的Adam动量与裁剪规则、Critic上一动作输入的直接路径，不执行optimizer更新。4500步两批256起点中，假设Adam步对Critic末端项的局部方向导数约+0.04046/+0.03318，对Robot项约−0.000030/+0.000228，对Box项约−0.000220/−0.000042。模型内局部方向不能代替真实效果；Critic占主导也不能独自证明算法错误。直接上一动作路径只解释部分末端价值方向。6000步额外分解六项Robot奖励：全局位置/全局姿态/身体位置/身体姿态/线速度/角速度的梯度范数约0.0109/0.0671/0.0663/0.2650/0.0996/0.2136，Critic末端项约1.669。它支持全局位置纠正信号较弱的判断，但仍只是一个冻结批次，不能据此直接确定新的权重。GPU采样不保证相同seed逐位产生相同起点，实际批次另存`starts.pt`并记录哈希；不把v1/v2的微小数值差当成同批次对照。两个独立CPU计算检查及三个真实GPU诊断均通过。见[4500步梯度记录](docs/hoi/force_contact/p7/autoresearch_20261114/gradient_originalrates_4500_v2.json)。

采集观测与训练历史变换也已做实际快照核对：新原学习率对照2000步的4096个环境，共4423680个输入值，Robot930部分逐位相同，Object150部分最大差9.54e-7。保存的最新状态/上一动作与history末项完全一致。该结果支持当前历史变换一致性，不等于证明所有Replay采样或未来WM rollout都正确。见[观测核对](docs/hoi/force_contact/p7/autoresearch_20261114/observation_parity_originalrates_2000.json)。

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
  --resume logs/hoi_refined_full_v3/hoi_0001000.pt
```

将路径替换成明确存在的完整快照。新输出目录名可以改变；环境数、batch、H、学习率、总步数、时间上限、reward、solver、reference路径表达及源码/依赖身份必须与原运行一致。不兼容会报错，不静默迁移或回退scratch。改变学习配置的试验从scratch开始。

当前原学习率快照 `logs/hoi_autoresearch_20261114/originalrates4096_h16_resume2/hoi_0006000.pt` 与本页脚本参数相同，可用新运行名和该明确路径严格续训。历史`2e-5`平衡学习率快照与新脚本学习率不同，不能直接用新默认参数续训；必须明确使用其原始配置。最终交付时会更新实际续训快照。

刚加载的完整状态可以逐位校验；后续GPU物理演算不保证逐位复现。GPU归约的细小差异可能随接触动力学放大，不能把“状态恢复一致”解释成“后续轨迹逐位相同”。

## 物理策略评估

以下为当前真实存在的候选快照示例；完整任务最多839个控制间隔：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.play \
  --ckpt logs/hoi_autoresearch_20261114/originalrates4096_h16_resume2/hoi_0006000.pt \
  --output-dir logs/hoi_policy_eval_v2 --max-steps 839 --headless
```

需要桌面窗口时用`MUJOCO_GL=glfw`和`--no-headless`。从frame0 reset，仅执行Actor动作，关闭动作/观测噪声；失败、timeout或clip-end会结束。输出记录reward、Box误差、接触、终止原因和冻结WM预测，不进行optimizer更新。

固定起点评估：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py \
  --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume2/hoi_0006000.pt \
  --output logs/hoi_fixed_eval_v2 \
  --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt
```

固定起点为`0,200,350,430,490,650,800`，固定seed2026。只有frame0属于完整任务评估；其余是从参考状态开始的区域诊断。固定轨迹从未用于拟合，但反复用于候选选择，属于验证集。新策略自己的物理轨迹也单独报告冻结WM误差。走到末帧、接触分类准确率高或loss有限，都不单独构成搬运成功。

对上述保存的真实轨迹补充Robot tracking误差（仅CPU计算，不重新训练或仿真）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv/bin/python scripts/hoi/measure_robot_tracking.py \
  --evaluation logs/hoi_fixed_eval_v2/evaluation.json \
  --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz \
  --output logs/hoi_fixed_eval_v2/robot_tracking.json
```

报告根部位置/姿态、tracked body位置、关节角RMSE，保留所有起点和失败轨迹。不同策略存活时长不同，不能仅用全episode平均误差排序；另列前20步作为事后补充诊断。该计算在两组共42个真实到达状态上与MuJoCo原生FK核对，最大位置差3.95e-7m。旧平衡学习率6000步候选的frame0根部误差均值0.158m，末段最大0.645m，仍有明确Robot tracking失败。

补充动作响应诊断发现：uniform候选2000步，在188个实际接触且响应可测的样本上，8步真实Box扰动约2.28mm，WM响应误差约2.41mm，弱于零响应基线。初态逐位相同、每步噪声对齐，模型没有更新。该有限动作扰动诊断提示：绝对位置预测改善仍不足以证明动作到Box的响应可靠。见[完整分组结果](docs/hoi/force_contact/p7/autoresearch_20261114/action_uniform_2000_v1.json)。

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

当前机器为RTX4090D 24GB。4096环境候选峰值GPU总占用约16GiB、进程RAM约6.5GiB；完整快照约3.32GB、保存约2.6秒。按目前吞吐，三小时约十份周期快照加最终快照，建议为每次运行预留约40GB及额外余量；更长的持续续训按每份3.32GB累加。不能将旧64环境约269MB/份的估计套用到4096环境。

`logs/运行名/`包含配置/身份、`learning.jsonl`（每次真实更新的loss与value/target尾部）、`prediction.jsonl`（在线拟合误差）、solver/接触诊断、完整checkpoint和保存耗时。异常现场单独保存，失败现场不是可续训checkpoint。

```bash
env -u PYTHONPATH .venv/bin/tensorboard --logdir logs/hoi_refined_full_v3/tb --port 6006
```

当前测试证据包括真实GPU生命周期23项通过。原学习率4096环境4500步快照的573个状态张量（3322898152字节）逐位恢复一致，979969个有效八步Replay窗口、1043750条transition以及全部Adam计数审计通过。相同恢复状态的后续GPU物理轨迹仍有差异，不保证逐位复现。长期学习和最终评估仍在进行。见[恢复记录](docs/hoi/force_contact/p7/autoresearch_20261114/resume_originalrates_4500.json)与[Replay审计](docs/hoi/force_contact/p7/autoresearch_20261114/replay_originalrates_4500.json)。

[唯一Master Plan](docs/hoi/force_contact/SMHOI_FORCE_AWARE_IMPLEMENTATION_PLAN.md)记录追加21600秒累计GPU进程预算。新账本为`logs/hoi_autoresearch_20261114/autoresearch.jsonl`，旧4665.199397秒账本保留。编译、失败试验、GPU测试和评估均按整个子进程生命周期计费；GPU试验不重叠。每组验证后的修改本地commit，没有push。

历史低Critic LR结果及源码归档说明见[前轮报告](docs/hoi/force_contact/p7/validation_20261114/critic_lr_comparison/REPORT.md)。旧快照若源码身份不同，需要对应源码归档，不能绕过当前检查加载。
