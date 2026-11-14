# 与成功 Robot-only 训练的对比与后续诊断

这是对上一轮结论的补充和修正，原始失败与报告保留。

## Reset：不是 SMHOI 改坏了足底或重复叠加坐标

外部仓库 HEAD `2ea2664bc40cc5d73dfff811a561073ae31463b9`，当前起点 `b37b45d52e13c6e920630bb74f44daaecfda935a`。两个仓库的 Robot 环境、command/reset、motion library、state IO、原始 Policy 完全同文件哈希；依赖版本也相同：Torch2.14.1+cu130、MuJoCo/mujoco-warp3.16.0、mjlab1.6.0、Warp1.18.0、NumPy2.5.4。没有升级或修改外部仓库。

两边各自 venv 构造的原生 Robot 碰撞体、30 body、30 joint、29 actuator 的参数相同。64 环境真实快照中的静态支撑位置与独立 CPU 场景加**一次** env origin 一致，最大误差4.18e-7m，没有重复平移。

| 几何检查 | 旧 Robot-only | 当前 HOI |
|---|---:|---:|
| frame0 足底–地面 | 12.2356 mm | 12.2356 mm |
| 全840帧最大足底–地面 | 24.7182 mm（155） | 24.7182 mm（155） |
| 原始 motion 加当前 Box，最大手–Box | 无 Box，不适用 | 50.7489 mm（453） |
| refined motion 加当前 Box，最大手–Box | 无 Box，不适用 | 44.1007 mm（406） |

旧 reset 会 clip soft joint limits；该 motion 全部在 limits 内（浮点超出不超过4.92e-9rad），所以它不能解释差异。当前无 lift/filter/重复 offset。

成功训练的 `hdmi.npz` SHA256 正好是当前 manifest 的 Robot 来源 `8da85c...9527`。原始 Part B 的 Robot 数组来自它；refined 不是逐数组相同文件：430–490附近59帧 pose 和61帧 velocity 被手臂 IK 修改，root/下肢不变。原 refinement 报告明确说没有做物理接触/碰撞验证。它降低了全局手–Box最大穿透，但不是碰撞消除算法：frame460甚至从25.6216mm增到38.1253mm。

## 小部分穿透能否容忍：看动态响应，不能只看 reset 静态最大值

用旧仓库原有12k checkpoint与原有环境真实播放839个控制间隔，无 robot_failure/overflow，reward sum79.0169（按0.1/步上界约0.9418）。初态足底12.236mm，第10步最大0.467mm；全部子步足底穿透中位0.643mm、P95 3.757mm、P99 7.335mm。后续动态也有短时接触穿透，不能宣称完全零穿透。

MuJoCo 用 soft constraints 处理接触，非零接触穿透并不自动等于实现错误；其响应受 solref/solimp 控制。这里没有调软碰撞、提高容忍阈值或隐藏记录。[MuJoCo 官方说明](https://mujoco.readthedocs.io/en/stable/computation.html)。

当前 HOI 的五帧 scratch Actor 诊断不做任何 optimizer 更新，reset/reference/资产保持原样。frame406/453/460 的手–Box初态重叠在第5个控制步已降为0；对应峰值原生手力约79.8/141.4/163.1 N。**解开重叠同时可能松手/失去抓持，不能当作搬运成功**。frame453在约0.52s再次出现18.067mm接触穿透，原始记录保留。不能只用第5步的零穿透宣称长期几何通过。这些记录支持“不是 reset 实现回归、动力学能够消退初始重叠”，不支持“reference已精确物理兼容”。

因此修正上轮判断：不再仅因原本就存在的足底初态穿透，把它当作禁止工程训练的独立理由。1mm保持报告带，原signed distance和历史FAIL不改。手–Box reference兼容和真实抓持应单独报告，不能把两种穿透混成一个44.1mm指标。当前没有证据要求为了 reset 修复而改参考 motion 或原生资产。

## Critic：原学习率相同，但任务和数据规模不同

| 参数 | 成功 Robot-only | HOI原短跑 |
|---|---:|---:|
| 初始 WM/Actor/Critic LR | 2e-4 / 2e-4 / 2e-4 | 相同 |
| 环境数 | 4096 | 64 |
| WM batch | 2048 | 256 |
| Actor batch | 4096 | 256 |
| Replay行数/环境 | 1000 | 256 |
| Horizon | 32 | 32 |
| observation/reset noise、DR | 开启 | 关闭 |
| 网络/任务 | Robot-only | 已批准的 Joint WM / Actor B / Critic B+ / HOI reward |

TD(λ)、Adam和cosine schedule没有因本轮诊断改变。新加入的特征和任务需要重新验证，不能把旧训练能用2e-4直接等价成新配置也必定稳定，也不能反过来仅凭loss增长断言是LR设错。

冻结350 checkpoint诊断严格加载其对应旧源码，0物理步、0optimizer更新：TD目标均值-50.9476，若只计算已有reward的回报项则均值-0.1194，value自举贡献-50.8282。H32末端想象关节速度max697.82rad/s，真实Replaymax13.8624；H16时对应max8.9468。极端previous-action输入达到162.99。公式和mask校验通过，但早期WM外推与Actor/Critic反馈明显失真。

所有对照保留seed0、初始三套LR2e-4、原Adam/cosine schedule、reward/reference/碰撞资产。每组从scratch开始；只有512组内部使用完全相同配置续训。下面的loss是实际日志中的最后一个Critic minibatch MSE，不是epoch均值，也不是任务分数。

| 实验 | 控制步/Actor累计更新 | Critic loss峰值 | 最后loss | 结论 |
|---|---:|---:|---:|---|
| E64/B256/H32，WM启动50 | 500 / 134 | 109046.01 | 12894.80 | 持续失稳 |
| 仅H32→H16 | 最后记录iteration484 / 128 | 127504.55 | 20750.83 | 未修复；保留350快照后人工中止节约预算 |
| 仅WM启动50→200 | 650 / 44 | 112217.35 | 13.96 | 巨大尖峰后下降；更新数不足，不能证明稳定 |
| E512/B512/H16，WM batch仍256 | 275→425→575 / 164 | 753.56 | 719.53 | 较低峰值但仍失稳，不晋升正式配置 |

H16中止是针对本实验进程的SIGINT，保存了操作理由和失败现场，不能记成原生solver错误。512组首次44次Actor更新loss最高仅0.576，续训104次后已到51.12，164次后到719.53；这正说明不能只看很短的稳定开头。

缩小环境数但保留UTD0.4，也显著改变了训练/数据比例。用名义训练样本槽位估算（实际mask会减少样本，minibatches只分块不额外乘4）：

- WM：`UTD × 10 × WM_batch × 8 / num_envs`，原4096环境是16，E64/B256是128（8倍），E512/B256是16。
- Critic：`UTD × 5 × Actor_batch × H / num_envs`，原配置64，E64/B256/H32是256（4倍），E64/H16是128，E512/B512/H16是32。

这解释了为什么“小规模同学习率”不等价于原训练超参数组合，但并没有单独证明根因。512组仍不同于原配置（H、任务、特征、扰动等），它的失败排除了简单扩大在线数据即可修好的结论。

512最终快照的冻结诊断：reward-only目标均值+0.3505，value自举贡献-117.3654，实际TD目标均值-117.0149；初始状态value均值-92.3821。该次H16末端关节速度max3.988rad/s，没有旧H32的697.82极端外推，Critic仍失稳。因此“WM长程外推、Actor与自举相互反馈”是有证据的风险链条，**尚不能把它确诊为唯一根因或断言只是学习率错误**。TD目标独立double递推、终止mask和Replay审计没有发现实现错误。保留原目标、奖励与检查，不通过缩放loss隐藏数值。

## 工程闭环、恢复、预测与任务表现

最新同源码快照：`logs/hoi_validation_20261114/data_ratio512_resume2_v9/hoi_0000575.pt`，SHA256 `50f392fa911139fd0793bdefa976d2a629a20d1a24f2104e54c51e6b0720bcb5`。源代码身份仍为 `dc56cf18a52b0071991abc13666716db6b83e0a4dd969639e70503b6d42dbafa`，本轮没有改动src，不需要绕过旧快照契约。

- 累计真实Adam步数：WM2140、Actor164、Critic3280；模型/优化器状态一致。
- 512环境、Replay256；CPU穷举106163个有效八步窗口、128389个保留transition，所有时序/episode/terminal/bootstrap检查通过。保留区间包含2403次robot_failure、277次clip_end；object_failure/timeout为0，不是全任务成功。
- 严格加载比较573个tensor、608014568字节，逐位一致。随后相同状态、相同第一步动作的GPU求解仍不逐位确定：第一步qpos差7.67e-7、qvel差3.58e-5；八步后qpos差5.29e-4、qvel差0.0557。加载正确不能承诺长期轨迹逐位复现。
- 真实物理Actor play从frame0开始，第42步robot_failure，0optimizer更新、没有solver overflow。没有搬运成功。
- 新播放轨迹32窗口上，Robot八步归一化MSE0.16725，对照零residual先验0.80922；Box八步位置误差8.296mm，对照2.723mm。只支持这条episode上的Robot预测拟合改善，Box仍差；不支持整体学习/策略表现改善。

所有训练由原Trainer.run、Replay、WMTrainer、Actor BPTT、Critic TD(lambda)、Adam和完整checkpoint完成，无reference-PD或离线采集流程。额外reset和旧Robot播放仅用于诊断，其数据没有送入训练Replay。

## 资源、复现和交付边界

用户清理后磁盘约40GB，本轮保留所有新快照后约37GB；磁盘阻塞解除。E64/H32峰值GPU约2.4GB，512组约3.13GB、进程RSS约3.96GB；512完整快照约608.27MB，保存约0.6秒；alternating阶段约0.7向量步/s（约358条物理transition/s）。320000步粗略外推约5.3天，不是长期性能保证。512若仍保留80份快照需48.7GB，超过目前剩余空间；尚未推荐它作为正式配置，不能套用64配置的21.5GB估计。

[逐轮配置、loss与资源](EVIDENCE.json)、[完整预算账本](autoresearch.jsonl)、[实际命令记录](commands.sh)和各组完整learning曲线在本目录；原始日志、全部checkpoint和失败现场留在 `logs/hoi_validation_20261114/`。源码归档保留旧身份对应的严格加载路径，没有切换/reset任何仓库。当前Master Plan/provenance未再修改，reference哈希不变。

![仓库、reset响应与学习曲线](comparison.png)

**工程链路：已实测扩大到512环境并完成保存恢复。学习稳定性：未通过。策略改善：未证明。完整搬运：未完成。full-train ready=false。** `configs/hoi/refined_full.sh` 保留可运行的原候选参数和准确scratch/resume命令，但已经注明实测学习失败；本轮没有启动正式长训练。

下一步具体待审查的是[Critic学习率单变量实验](../CRITIC_LR_PROPOSAL.md)。它尚未执行，不能保证能修复。必须有额外GPU预算与受保护参数的明确授权，才继续这一对照；不把这些缺口改成通过状态。

最终累计保守计费 **3493.679236秒 / 3600秒（58.23分钟）**，剩余106.320764秒；包含进程导入、CPU检查和失败实验时间，未把低利用率时段扣除。该余量不足以完成下一个有匹配更新次数的训练对照。最新相关回归测试 **10/10通过**（7.59秒；计费进程10.20秒），不与之前50项或历史123项相加。所有新增诊断脚本完成实际运行、ruff和语法检查。
