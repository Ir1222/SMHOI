# P3实验spec与已完成的起点选择

C1两种方式已完成：完整状态分支在+500的三次名义重复均通过任务，权重初始化分支在+500的两次均未通过。根据[已记录决策](../P3_INITIALIZATION_DECISION.json)，选择`c2_fork_seed0_u500.json`继续；initialize版C2保留为未执行提案，不计为实验结果。

这些文件不是实测结果。S2F/500恢复稳定放置但搬运误差较大，S2重建状态的短期tracking较好但释放不稳定。因此短程GPU续训对照核查后，先串行运行C1 fork与C1 initialize各500次新Actor更新，分别与匹配初始化的S2F/S2比较；之后选择C2的初始化方式。两种方式不能混为单变量比较。

C1/C2均从原5000同一来源重新开始相应配方，不从另一个候选的训练末状态继续。C1只改30%完整起点；C2在此基础上替换余下70%的采样。time、physical、target与LR改动均关闭。

执行一个已选定spec：

```bash
env -u PYTHONPATH .venv/bin/python scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/planned_specs/c2_fork_seed0_u500.json
```

source_sampled_coverage SHA：`dcf5397eae95ac19bbaf6ec1a30b957770694a6d073adacfeb1af0665f46253c`。该源码包括实际WM/Actor批次覆盖诊断。

C2及后续新候选的墙钟上限预设12小时，为胜出配置后续严格resume留出余量；当前短筛仍在500次新Actor更新时停止。max_hours是未触发的运行上限差异，不是额外训练预算；实际训练/辅助采集transition数单列记录。

P4剩余时间输入候选预备了`v3_c1_time_fork_seed0_u500.json`和`v3_c2_time_fork_seed0_u500.json`两份互斥的起点配方。C2补测已完成：三次名义任务通过，但Root p95均超过30cm，同一validation_00发生掉箱。按[覆盖选择记录](../P3_COVERAGE_DECISION.json)，保留C1作为主要稳定性对照，已启动V3 C1；V3 C2保持未执行。它们从共同原5000重新开始，只在相应覆盖对照上增加Critic remaining-time；physical MC、target和LR修改均关闭。

MC对照的两份spec：`v1_c1_mc_fork_seed0_u500.json`（无time）和`v1_c1_time_mc_fork_seed0_u500.json`（有time）。最初预备时计划等V3结果后二选一，实测取舍导致下述有界补充。相对各自C1或V3控制，只新增独立物理训练回报辅助损失权重0.25。共同来源仍为原5000完整状态，500次新Actor预算；额外物理训练transition另记，不能当成等物理交互预算。collector只用`critic_training`数据，默认frame0/490、间隔250更新、缓存最大年龄250，target与LR改动仍关闭。

上述预备安排已由实测结果更新：V3任务完成且价值高估下降，但Box姿态退化，暂不合并time。为识别time与MC的配合关系，两个MC spec均进入串行有界对照，time+MC已启动，no-time+MC随后；这是[正式计划](../../../../docs/hoi/TRAINING_STABILITY_PLAN_20261116.md)已记录的调整，不将V3误写为通过最终验收。


P4下一项已准备`v2_c1_target_td_fork_seed0_u500.json`：相对C1仅增加tau=0.005的TD target，每次Actor完成后推进一次EMA，Actor仍使用online Critic。`v2_c1_target_actor_fork_seed0_u500.json`是后续单独比较Actor也使用target的预备配置，尚未启动。两者均从共同原5000完整状态重新开始，不继承MC或time；是否执行及选择依据写入P4决策。当前准备文件不是已完成实验。


上述未启动target spec使用新冻结入口`source_target_screen`，核心代码SHA仍为`dcf5397eae95ac19bbaf6ec1a30b957770694a6d073adacfeb1af0665f46253c`。仅新增入口参数`checkpoint_interval=25000`（环境iterations），减少未来长训完整状态的存储占用；每250 Actor的紧凑评估快照、段结束/安全停止的完整保存仍保留。当前500短筛内旧周期和新周期均不触发中途完整保存，学习预算/算法不变。该运行参数从创建起固定，strict resume不改它。代价是较长的周期恢复间隔，不能将紧凑评估权重当作可resume状态。

MC两次名义完成后，根据记录的位置收益与接触取舍，实际下一项改选`v2_c1_mc_target_td_fork_seed0_u500.json`，相对无time MC只新增TD target。先前两份无MC target仍未执行；详见P4_MC_SCREEN_DECISION.json，不把准备配置当作完成结果。


下一阶段Actor基础LR的两个备用spec：`l1_c1_mc_fork_seed0_u500.json`与`l1_c1_mc_target_td_fork_seed0_u500.json`，都把相应控制的2e-4改为5e-5，Critic/WM基础LR不变，不启用新的Actor-budget衰减。这两个当前均未执行；等待TD-only对照后选择，不把未验证target默认合入。保留旧的长周期轻微余弦因子，真正按Actor预算衰减是之后独立L2因素。


另准备`v2_c1_mc_target_actor_fork_seed0_u500.json`，相对正在执行的MC+TD target只改变Actor末端价值也取target，保留输入状态梯度；MC、tau和LR都不变。是否执行取决于TD-only最终物理结果及剩余问题，它目前只是原P4计划中的独立备用对照，未作为已获收益模块。
