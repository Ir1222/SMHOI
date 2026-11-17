# HOI 稳定性修正：可执行实验与恢复说明

当前状态（2026-11-17更新）：R1/R2首轮诊断和S3短筛已完成，S3拒绝长训；未通过长期/多训练seed验收。原最优配置仍在 [best_known_20261116](best_known_20261116/README.md)。下一阶段与full-train流程见[当前执行计划](WORLD_MODEL_FULL_TRAIN_PLAN_20261117.md)，固定验收依据见[稳定性原计划](TRAINING_STABILITY_PLAN_20261116.md)，逐项实测见[进度报告](PROGRESS_REPORT_20261117.md)与[实验日志](../../outputs/hoi/stability_20261116/autoresearch.md)。本文件介绍已有入口与恢复语义，不将下文历史候选参数列为已验证的最终配方。

## 运行约定

所有命令在 `/home/han/pyx/SMHOI` 执行，使用本项目 `.venv/bin/python`，清除外部 `PYTHONPATH`，保留现有物理资产和参考。新算法源码必须先冻结，训练、播放和恢复都匹配 checkpoint 的源码身份；不关闭strict resume检查。

```bash
env -u PYTHONPATH .venv/bin/python scripts/hoi/freeze_source.py outputs/hoi/stability_20261116/source_NAME
```

每次选择一个新目录，已存在的运行目录不会覆盖。`--actor-updates`在候选入口表示**新增实际Actor更新数**，不是日志中的environment iteration，也不是WM更新数。原5000完整状态继承Actor=1784，因此新增500后是2284；紧凑快照文件名使用该Actor绝对计数。

## 三种不同的初始化/恢复

| 模式 | 入口 | 保留的状态 | 用途 |
|---|---|---|---|
|权重初始化|`train_stability_candidate.py --initialize`|WM/Actor/Critic权重；新增特征按声明迁移|优化器、Replay、sampler、启动流程重新建立的受控实验|
|完整状态分叉|`train_stability_candidate.py --fork-from`|模型、Adam、Replay、sampler、仿真、RNG、计数与startup|在明确允许的算法开关上作消融；保存迁移前后配置和源码|
|严格续训|`resume_segment.py --checkpoint`|整个新实验状态及相同算法合同|延长同一实验的停止边界；不更换学习率合同或算法|

候选入口未写`--initialize`时默认从原 `logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt` 导入权重。`--fork-rng-seed`是显式RNG重置，普通fork保留来源RNG；不同评估seed不能当成多个训练seed。

最终从原非anchor 18350来源重做完整流程时，必须显式使用`--initialize logs/hoi_refined_full_v3_continue/hoi_0018350.pt --initialization-layout legacy`；默认`anchor`用于同构5000来源。legacy路由沿用严格的非anchor→anchor权重迁移，计数、Adam、Replay与启动阶段重新建立；可以同时选择已获选的Critic time特征。监督器使用`mode: initialize`及`options.initialization_layout: legacy`。这一新增入口通过10项相关CLI/迁移/监督检查，尚不代表已完成18350长训复验；执行前需冻结包含新入口的源码，不能给已有旧源码快照传新参数。

示例（500次新Actor更新的S2完整状态分叉）：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/run_source_snapshot.py \
  --source outputs/hoi/stability_20261116/source_NAME \
  --script scripts/hoi/train_stability_candidate.py \
  --output logs/hoi_stability_20261116/EXPERIMENT_NAME \
  --variant s2 --actor-updates 500 \
  --fork-from logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt
```

示例中的`NAME`需替换为对应的实际源码/实验目录，不是已经训练出的模型。

## 默认关闭的算法选项

| 选项 | 初始候选 | 语义及比较对象 |
|---|---|---|
|`--variant b0`|原MSE、单位样本权重|只加完整诊断和事务检查的原算法对照|
|`--variant s1`|survival加权MSE|对比同起点B0|
|`--variant s2`|survival加权Huber，delta=1|对比同起点S1|
|`--full-start-ratio`|0.3|C1：30% reset从frame0，其余原采样|
|`--phase-uniform-ratio` / `--normalized-hard-ratio`|0.4 / 0.3|C2：和0.3 full合计1.0，阶段均匀及自然剩余回报归一化困难采样|
|`--physical-critic-weight`|0.25|仅独立训练rollout的MC监督；不使用验证/测试数据|
|`--target-critic-tau`|0.005|每次成功Actor更新一次EMA，仅TD bootstrap默认使用|
|`--actor-use-target-critic`|另一个独立实验|Actor末端值也用target；保留对输入状态的梯度|
|`--critic-remaining-time`|独立实验|Critic增加自然剩余时间输入，Actor和奖励不变；原因见时间混淆诊断|
|`--critic-horizon-scale`|H1，要求time输入|统一输出V=(1-gamma**T)*U，T为参考自然剩余步数；迁移继承raw网络并明确改变价值函数|
|`--actor-lr`|5e-5|降低Actor基础LR，对比原2e-4|
|`--critic-lr`|1e-4|独立Critic基础LR候选|
|`--actor-decay-updates`|8000|前1000新Actor更新保持，然后余弦衰减，到新更新8000达到基础LR的10%；计划总预算10000|
|`--max-hours`|按计划明确设置|实际墙钟停止预算；不改变Actor更新日程定义|

**不要把全部开关一次加入实验。** C1、C2、物理监督、target、time、低LR和衰减分别比较，再合并有实测收益的项。full/phase/hard的配置比例不是Replay实际比例，应查看`coverage.jsonl`。物理监督额外环境步见`physical_critic.jsonl`，报告算法收益时同时报告额外采集预算。

当前候选入口仅在传入相应非零/true选项时覆盖来源配置。因此从已启用某项的完整状态fork时，省略选项会继承它，**不能据省略参数声称禁用了该项**。首轮正式消融都从同一个原5000完整状态或同一权重初始化配方开始。

## 剩余时间迁移

时间特征为`(clip_length - 1 - current_frame) / (clip_length - 1)`，frame0=1，frame839=0。Critic输入1024→1025，内部特征148→149；Actor历史1080、goal839、action29不变。新增第一层列置零；完整分叉中对应Adam两阶矩新增列也为零，旧列及step原样保留。target Critic和物理辅助输入使用同一时刻定义。

旧的非anchor权重可先按原有9列anchor迁移，同时追加time零列。新版本自己的恢复严格核对新schema。禁止从已有time模型直接丢掉该输入；禁止给已装入旧物理监督样本的完整状态直接补time列，因为旧缓存没有保存可恢复的frame标签。相关消融应从共同原始状态开始，或先引入time再采集新训练样本，不能伪填时间。

## 长分支监督与续训

`scripts/hoi/supervise_candidate.py --spec SPEC.json`支持`initialize`、`fork`、`resume`。spec包含实际source/checkpoint/run/output、variant、新增Actor预算、算法options及正式计划中的early_stop阈值。每250新更新作独立frame0评估，每1000增加分段；连续两次严重退化向自己的训练子进程发停止信号，完整边界保存后退出。监督器不自动回滚、不自动登记最佳。

```json
{
  "source": "outputs/hoi/stability_20261116/source_NAME",
  "checkpoint": "logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt",
  "run": "logs/hoi_stability_20261116/EXPERIMENT_NAME",
  "output": "outputs/hoi/stability_20261116/EXPERIMENT_NAME",
  "mode": "fork",
  "variant": "s2",
  "actor_updates": 500,
  "options": {},
  "early_stop": {
    "patience": 2,
    "limits": {"root_mean_m": 0.46, "box_mean_m": 0.18, "box_final_m": 0.30}
  }
}
```

直接调用`resume_segment.py --actor-updates`则要求**目标绝对Actor计数**，例如从绝对2284恢复再跑500应填2784。监督器会根据新增预算自动换算。改变time/loss/采样/LR等需显式实验分叉，不能在严格resume中修改。

## 评估与播放

```bash
bash configs/hoi/play_policy.sh logs/hoi_stability_20261116/RUN/hoi_eval_actor_NNNNNNN.pt
```

播放入口验证源码内容哈希并选择对应冻结源码。`hoi_eval_actor_*.pt`是评估权重，**不能完整resume**。`hoi_000NNNN.pt`是完整恢复点，其编号是environment iteration；实际Actor计数以checkpoint内`optimizer_steps`为准。

独立评估使用匹配源码执行`evaluate_suite.py --checkpoint ... --output ... --starts 0 490 --seed 0 --tracking-metrics --value-calibration`。名义重复、validation扰动、final_test扰动和Critic训练数据分开记录，最终测试不能用于选择训练改动。

保留原始旧模型、全部已比较候选的紧凑权重及必要完整状态。失败实验完整状态如压缩，必须完整解压流SHA验证通过，恢复命令在对应`.pt.archive.json`中；原训练目录不做归档或删除。


## 长训恢复点与磁盘安排

候选入口新增`--checkpoint-interval`，单位为环境iterations，只影响完整恢复点周期；默认仍继承来源配置。新建target候选预设25000，以适应目前磁盘余量。每250次Actor更新仍保存可播放的紧凑评估权重；段结束、数值失败保护和监督器安全停止仍保存完整状态。周期恢复间隔变长是明确的运行取舍，不影响优化器预算和学习日程。该值写入配置合同，严格resume不修改；短筛500更新内两个周期均不会触发额外中途完整保存。

已完成本轮候选的完整状态可通过`archive_experiment_checkpoint.py`无损压缩，工具先流式解压核对SHA再移除未压缩副本；恢复命令在对应`.pt.archive.json`。原用户模型不在归档工具允许路径内。每段长训启动前仍须检查可用空间，不能凭减少周期便宣称多seed存储预算已全部满足。


W1已完成并拒绝：+500两次Box最终误差60.4/92.6cm，Root p95约1m。训练失败窗口召回100%未转化为固定验证路径或闭环收益。见`outputs/hoi/stability_20261116/WM_FAILURE_SAMPLING_SCREEN.md`。下一步P5弱行为约束先做同原生状态teacher动作干预，测后决定，不继续叠加W1。


已保存MC状态的分组分析进一步区分训练与冻结回放：826个frame0 carry训练世界经历104–217次Actor更新，当前Actor1步接触率95.9%，相同阶段频数下完整冻结回放仅75.4–75.9%。噪声与历史状态未隔离，不能归因于唯一因素；见`outputs/hoi/stability_20261116/TRAINING_VS_FROZEN_POLICY_ANALYSIS.md`。这不改变当前A1训练或验收门槛。


## H1有限时域价值参数化

实现 `e6553b5`，冻结源码 `outputs/hoi/stability_20261116/source_horizon_value`，核心SHA `c98df0ff70f1882f82b564fcbdfde65b9b87a94ddf5a010b8667e5c7471eb959`。相对time+MC仅新增输出参数化；完整配置核查与实测结果入口为 [H1记录](../../outputs/hoi/stability_20261116/FINITE_HORIZON_VALUE_SCREEN.md)。

原始启动指令如下；它会拒绝已存在的run/output目录。重现实验应先复制spec并给run/output填入新的目录，保留source、checkpoint和全部学习设置。

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python \
  scripts/hoi/supervise_candidate.py \
  --spec outputs/hoi/stability_20261116/planned_specs/h1_time_mc_horizon_fork_seed0_u500.json
```

H1默认关闭，不影响旧训练入口。若已训练模型开启H1，省略CLI参数仍继承它；禁止通过普通resume或未声明迁移关闭。自然终点V=0不代表提前失败预测正确，必须同时通过完整物理任务和原tracking门槛。该候选目前没有升级原best。
