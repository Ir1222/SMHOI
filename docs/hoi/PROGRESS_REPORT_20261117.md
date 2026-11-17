# HOI 修正实验进度：2026-11-17

尚无同时通过任务、Robot / Box精度、扰动和长训稳定性验收的新配方，原best不替换。R0完整恢复边界已验证；R2-E在新增2151次Actor后捕获低survival负尾事件并完成同batch干预。V4两支500更新已完成：control末次任务3/3、上界修正0/3，修正被拒绝长训。G1固定采样的gamma0.999也已完成500更新，末次名义0/3、validation00失败，拒绝长训。本轮训练与评估进程均已结束，正在依据失败证据收束下一阶段；尚无验证成功的修正版。详见[当前执行计划](WORLD_MODEL_FULL_TRAIN_PLAN_20261117.md)与[G1状态](../../outputs/hoi/stability_20261117/discount_screen/status.json)。

## 与原 5000 / 10000 直接比较

以下保留早期同一评估seed=1的横向比较，均为冻结策略、无动作噪声、frame 0 出发的完整839步；不是各模型多次重复的汇总或最终排名。数值越低越好；p95为单条轨迹的时间分位数，不是跨实验置信区间。Root仅代表pelvis全局XY，不代表全部Robot姿态指标。两个原模型来自 `logs/hoi_refined_anchor_v2_6h_continuous`。

| 版本 | Root XY mean / p95（cm） | Box mean / p95 / final（cm） |
|---|---:|---:|
| 原 5000 | 23.10 / 65.12 | 8.53 / 23.56 / 8.83 |
| 原 10000 | 42.98 / 172.29 | 7.45 / 21.10 / 6.04 |
| C1：完整起点覆盖 | 10.93 / 24.29 | 8.15 / 19.56 / 9.06 |
| C2：阶段混合采样 | 10.84 / 31.31 | 6.91 / 16.92 / 8.15 |
| V3：C1 + 时间特征 | 11.30 / 24.96 | 7.22 / 18.54 / 8.11 |
| MC：C1 + 真实回报监督，无时间特征 | 10.85 / 20.18 | 5.46 / 13.98 / 5.03 |

- **C1保留为短程行为参考。** 早期三次名义任务均通过，已测validation_00也通过；Root mean为10.93–11.61cm、p95为22.95–24.29cm。Box mean为8.15–8.35cm，最终9.06–9.31cm，仍不够精确；相对原10000表中那次Box mean/final没有改善。一次重复的关节p95略超次级非退化阈值。后续R2零更新重复已核对权重逐张量一致，Root p95仍出现38.94cm，说明早期三次范围不能当作稳定保证；新候选应与同期重跑的C1比较。
- **C2值得对比Box轨迹。** 三次名义任务均通过，Box mean为5.51–6.97cm、p95为15.82–16.98cm、最终4.14–8.34cm；但validation_00出现放置失败，最终误差66.37cm。Root尾部误差也比C1大，不能称鲁棒升级。
- **无time的MC分支位置精度最好，但双手接触不合格。** 三次Box mean为4.80–5.46cm、最终2.93–5.03cm，均完成稳定放置；参考双手接触阶段的实际双手接触召回率仅77.6–77.9%，低于90%门槛。不能仅凭位置误差将它推广。
- **V3时间特征分支**三次名义任务和validation_00通过，但Box姿态p95约0.225rad，超过固定非退化门槛0.171rad。

原5000三次均能稳定放置，但搬运最大误差30.58–32.21cm略超预先固定的30cm过程门槛，所以新协议任务计分未通过。这不抹去它作为用户认可基线的价值。原10000已补齐seed0/1/2三次名义重复：任务2/3通过，seed2掉箱、最终Box误差143.69cm；三次Root mean为39.59/42.98/61.01cm。seed1/2初态和首动作相同、后续出现细小差异并累积；具体数值来源尚未隔离，不能把这三次当独立初态鲁棒率。见[原10000补测](../../outputs/hoi/stability_20261116/BASELINE10000_REPEAT_REPORT.md)。

上述新候选均从原5000的完整状态分叉，只新增500次Actor更新；不是从头训练或与原10000预算匹配的长训结论。三个评估seed是同一个训练模型的重复rollout，不是三个独立训练seed。

## 回放入口

在项目根目录执行，建议先看C1，再看C2；第三个用于检查位置改善是否值得接触代价。

```bash
bash configs/hoi/play_policy.sh logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt
bash configs/hoi/play_policy.sh logs/hoi_stability_20261116/c2_fork_seed0_u500/hoi_eval_actor_0002284.pt
bash configs/hoi/play_policy.sh logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt
```

三条路径已通过 `--resolve-only` 源码身份解析。它们是评估权重，不是包含全部优化器和Replay的resume文件；2284为绝对Actor更新计数（原1784 + 新500），对应本分支环境iteration6249，不能与原文件名的5000/10000直接比较。

## 已完成的修改和实验

| 项目 | 实际做法 | 实测结果 / 决策 |
|---|---|---|
| 原最优归档与评估 | 保存完整配置、命令、源码身份；统一完整任务、分阶段、接触、姿态/速度及初态扰动评价 | 原模型保留；按真实物理结果选模 |
| 数值保护 | 记录全部Critic minibatch及尾部统计；异常证据；Actor/Critic/Adam/EMA事务回退；更新前检查 | 软件测试、GPU更新及严格恢复验证通过；不能代替策略效果验证 |
| B0/S1/S2及完整分叉对照 | 原算法、survival加权、Huber+survival；分别重建训练状态或保留全部状态 | 单改loss不够；S2可短暂改善后再退化；完整状态B0F仍退化 |
| C1/C2覆盖 | C1固定30%从frame0重置；C2混合完整起点、均匀阶段与归一化困难度 | 得到目前有用的候选，但未通过全部验收 |
| V3 / 真实MC监督 | Critic加剩余时间信息；另用冻结策略的真实折扣回报监督Critic | 时间特征或MC有局部收益，仍存在姿态、Root尾部或双手接触代价 |
| 慢target Critic | 分别只用于TD、同时用于Actor末端价值 | TD分支最终在781/779步失败；Actor分支中期35步失败，后续物理求解出现非有限数值，淘汰 |
| L1低Actor学习率 | 2e-4降为5e-5 | +250任务通过；+500双手接触约61%，未解决持续退化；L2长日程未运行 |
| W1失败窗口采样 | WM加入5%真实失败末端窗口配额 | 训练失败样本拟合改善，但最终Box误差60.4/92.6cm，淘汰 |
| A1弱teacher约束 | 用冻结C1的动作作小权重约束 | 接触约99%，最终Box误差66.2/63.5cm，淘汰 |
| H1有限时域价值 | 用自然剩余长度约束Critic输出尺度 | 末段价值偏差接近零，最终Box仍偏63.7/63.9cm，淘汰 |
| M2更频繁MC刷新 | 采集间隔与最大数据年龄从250降为50，完成500新Actor更新 | 两次最终Box误差3.19/3.40m、双手接触0%，淘汰 |
| 冻结动作噪声诊断 | 同一冻结模型分别用0 / 0.1动作噪声回放 | MC接触提升至81.7–83.1%，仍未过90%；噪声差异不能单独解释问题 |
| R1局部动作响应 | C1、MC各4096训练状态，匹配动作干预与噪声，零学习 | 一步合成奖励方向一致率约99.4%/99.6%；不证明所有接触方向或罕见H16状态准确 |
| R2实际Actor提议 | C1一次临时Adam更新，0/0.25/1倍参数增量，16步物理与六次完整任务 | 没有单调缩步收益；同起点即时奖励变化与WM预测同向，想象收益主要来自末端价值；完整剩余任务已补测：总体回报提高，但return阶段错向且有限自然时域价值越界；见文末R2-D更新 |
| S3冻结完整轨迹起点 | C1上25%共享Actor/Critic起点来自固定Actor完整真实轨迹，WM监督数据不变 | 完成500新Actor；最终名义1/3任务通过、全部tracking失败，拒绝长训 |
| R2-E真实异常干预 | 原算法新增2151 Actor后捕获零survival极端负target | MSE最大裁剪前梯度237.41；仅survival9.44、仅Huber2.52，局部传播已测，长期因果未完成 |
| V4正价值上界 | 同C1/+500完整状态两支各500 Actor | control末次任务3/3、V4 0/3；loss改善但任务更差，拒绝长训 |
| G1策略gamma0.999 | 采样gamma固定0.99；复用同期control；新增500 Actor | 末次任务0/3、validation00失败；实际长程回报降低且价值严重高估，拒绝长训 |
| 台面尺寸静态核查 | 保存姿态下比较20×20、18×34、20×34、34×34cm目标台COM投影裕量 | 大台面可能增加近边缘放置裕量，严重偏离仍在台外；尚未运行改变尺寸后的真实动力学 |

每项实验有独立配置与源码记录；没有把所有开关同时叠加为一个“修复版”。M2首步模型与历史对照并非逐位一致，单训练seed对照不足以证明唯一因果；原始审计已保留。

## 目前可以确认及尚未完成的部分

1. resume或重建优化器不是退化的必要条件：完整状态分叉也会变差。
2. 没有巨大Critic loss尖峰仍会出现明显策略退化，消除尖峰不足以解决问题。
3. Critic标量更准、旧缓存拟合更好，并不自动保证Actor得到正确控制方向；H1和M2分别否定了“仅校准末段值”或“仅缩短缓存年龄”就足够的判断。
4. 训练episode中Actor会持续更新；训练曲线对应的状态与最终冻结policy完整回放不同。R1/R2不支持“已访问状态的WM局部方向普遍错误”，但没有排除罕见分支、关键接触和完整任务覆盖问题。
5. 原v2的13844历史百万级事件未保留batch，不能逐位重放。本次R2-E已实测零survival尾部、极端动作惩罚、target−1212.76进入原MSE的完整局部链；同batch干预改变Critic和条件Actor提议。最初物理误差由WM还是Actor引发、该事件对长期任务的独立伤害仍未隔离。

S3在没有巨大尖峰的情况下仍明显退化：最大原始Critic MSE约3.052，TD target约[−2.787,21.834]；最终seed0/2的Box误差85.82/65.43cm，seed1通过任务但tracking仍未过。该结果支持分开调查数值异常与普通策略退化，不证明原尖峰无害。详见[S3完整结果](../../outputs/hoi/stability_20261116/FROZEN_START_SCREEN_REPORT.md)和[R1/R2报告](../../outputs/hoi/stability_20261116/WORLD_MODEL_CONTROL_RESPONSE_REPORT.md)。

原算法事件捕获及同batch干预已完成，见[最终状态](../../outputs/hoi/stability_20261117/r2e/status.json)。局部anomaly仍不是resume点，但已关联新的完整before_wm边界；完整张量恢复及固定记录索引的两次恢复更新通过，不承诺不中断轨迹逐位重现。见[R0报告](../../outputs/hoi/stability_20261117/r0/REPORT.md)。[R2-D离线报告](../../outputs/hoi/stability_20261117/r2d/REPORT.md)保留实测与因果缺口。超过旧退化阶段的完整训练（至少10000次新增Actor更新）、3个独立训练seed和未参与选模的最终测试均未完成。下一步流程是：采证与因果对照 → 无尖峰退化诊断 → 单因素500/1000短筛 → 原10000之后的续训对照 → 18350 warm-start完整训练 → best/final共同验收。台面尺寸独立消融，不替代这条主线。

原配置：[best_known README](best_known_20261116/README.md)。当前执行计划：[WORLD_MODEL_FULL_TRAIN_PLAN](WORLD_MODEL_FULL_TRAIN_PLAN_20261117.md)；原验收与历史消融：[TRAINING_STABILITY_PLAN](TRAINING_STABILITY_PLAN_20261116.md)。逐实验指标与原始证据：[MEASURED_RESULTS](../../outputs/hoi/stability_20261116/MEASURED_RESULTS.md)、[实施日志](../../outputs/hoi/stability_20261116/autoresearch.md)。


## 新增原算法无尖峰退化证据

原10000完整分叉+250 Actor的三次完整评估任务0/3通过，Box mean24.88–27.55cm；前250更新最大原始Critic MSE1.08842，最大|target|15.7138。真实frame0折扣回报均约14.958，反而高于历史原10000。阶段分解显示早期收益可掩盖后段放置损失；这是回报/任务排序不一致，不是已经证明gamma为唯一原因。见[中间报告](../../outputs/hoi/stability_20261117/r2e/INTERMEDIATE_U250_REPORT.md)。

同状态真实剩余回报对照已实现，使用原C1保存的同一次Actor提议、4096全状态恢复与baseline重复，0新优化器更新。初次尝试因显存不足失败；仅释放本诊断空闲Torch缓存后第二次已运行，不降低环境数或恢复条件。R2-E事件采证继续，尚未登记新best。


## R2-D已完成与V4修正执行状态

C1原生4096同起点的三支完整剩余任务与固定后续旧策略对照均已完成，合计13,746,176真实环境转移、0训练更新。全程full提议的总体真实回报提高0.02492，不能概括为整体方向反了；return阶段预测尾部+0.02957，固定旧策略续行的真实尾部−0.00754（baseline重复+0.000205）。更确定的错误是946条想象尾部、942条实际到达状态的Critic尾部超过有限自然任务的理论最大剩余回报，见[原生报告](../../outputs/hoi/stability_20261117/r2d/NATIVE_REMAINING_REPORT.md)与[上界审计](../../outputs/hoi/stability_20261117/r2d/finite_value_bound_audit.json)。

V4已实现显式开启的有限自然时域正值上界，对Actor/TD bootstrap及TD目标投影，原始Critic值与负值保留；不改gamma、奖励、H16、LR、采样或网络结构。55项相关测试通过；128条记录样本的GPU软件检查及CPU暂存中间激活的完整4096条件提议均通过。完整批量无干预重复最大参数差6.71e-8、与历史原提议最大差2.07e-7，均小于预登记2e-6门槛；上界触发25.235%。这只证明更新实现兼容、修正实际生效，尚无训练效果结论。常规GPU全批量复核仍在训练队列首项，见[完整批量核验](../../outputs/hoi/stability_20261117/r2d/bounded_full_offload/REPORT.md)。后续已启动[有界队列](../../outputs/hoi/stability_20261117/finite_bound_screen/status.json)：R2-E释放显存→完整batch兼容门槛→同一C1/+500完整状态的control与仅加上界两支各500更新→每250及最终3次名义/validation00评估→逐阶段commit。没有自动推广和full train。

旧H1曾消除末段价值偏差而Box仍失败；因此V4只是一项有确定错误依据的单因素修正，尚未证明解决全部训练退化。历史极端负target事件仍由R2-E采证；原best不变。

完整batch补充：在CPU暂存autograd中间激活后，4096记录batch的原方法重复及历史提议比较均通过2e-6参数差门槛；上界触发25.235%，实际改变非零参数提议。见[复核报告](../../outputs/hoi/stability_20261117/r2d/bounded_full_offload/REPORT.md)。训练配置未改变，500对照仍等待R2-E释放显存。


## R2-E实际事件与当前训练更新

原算法采证在新增2151次Actor后，于iteration15379捕获TD target−1212.76的事件并在Actor backward/Critic拟合前停止。真实事件链确认零survival尾部仍进入原Critic valid样本；动作变化和关节限位负惩罚形成该极端target。同batch最大裁剪前Critic梯度：原MSE237.41、仅survival9.44、仅Huber2.52；干预改变条件下一Actor提议，超过无干预重复数值差，但尚无长期物理因果结论。详见[事件实测报告](../../outputs/hoi/stability_20261117/r2e/CAUSAL_EVENT_REPORT.md)。

V4两支500更新训练已通过常规GPU完整4096兼容门槛，control先启动，bounded随后串行运行；实时状态见[队列](../../outputs/hoi/stability_20261117/finite_bound_screen/status.json)。它们共有survival+Huber，唯一算法差异为有限正价值上界；V4本身不处理此次负target，不能将两条问题混为同一修复。尚无新best。


## V4配对训练最终决定

两支各500新增Actor及全部评估完成。control末次任务3/3通过、validation00通过；V4末次任务0/3、validation00失败，Box最终误差67.05–73.29cm。两者tracking均未达标；V4末次原始MSE更低、真实frame0折扣回报更高，但任务更差，因此拒绝V4长训，原best不变。详见[最终对照报告](../../outputs/hoi/stability_20261117/finite_bound_screen/REPORT.md)。下一阶段需针对已实测的奖励/任务排序冲突登记单因素目标实验；增大gamma的既有数据重评分只提供假设依据，尚不是训练验证。


## G1长程目标候选（尚未有训练效果）

按同期已保存轨迹的奖励/任务排序冲突，登记Actor/TD gamma0.99→0.999的500新增Actor短筛。采样器仍用0.99/g_max18并保留全部统计，上界关闭；奖励、H16、LR、Huber+survival、30%frame0不变。显式分叉入口和59项对应检查已完成，接下来全batch兼容门槛后启动实际训练。源Critic/Adam仍继承旧折扣，不能称初始价值已校准。详见[预登记](../../outputs/hoi/stability_20261117/discount_screen/PLAN.md)与[实现核查](../../outputs/hoi/stability_20261117/discount_screen/IMPLEMENTATION.md)。尚无新best。


## G1 +250实际结果（+500尚在运行）

同起点只改Actor/TD gamma0.99→0.999、保持采样gamma0.99的G1已完成中期839步物理评估：任务失败，Root mean65.78cm、Box mean211.97cm/final355.86cm，双手接触0%。对已存轨迹统一按gamma0.999评分，比同期control低30.90875；并非真实长程收益提高。Critic平均偏差+50.18193，最后50帧预测均值55.88而实际剩余回报1.85；593/839个真实状态超过有限任务理论价值上界。见[中期实测](../../outputs/hoi/stability_20261117/discount_screen/MIDPOINT.md)。最终500复核仍按预登记执行；这些值不能冒充最终结果或单独导数因果证明。尚无新best。


## G1最终决定与剩余工作

固定采样gamma0.99的策略gamma0.999候选已完成500新增Actor、5000 WM、10000 Critic及5,120,000训练环境转移；全部5次839步评估结束。末次名义任务0/3、Tracking 0/3，validation00失败，拒绝长训，原best不变。末次Box mean9.94/16.25/19.55cm、final10.16/58.25/65.21cm；seed0稳定落放但搬运最大误差32.60cm超固定30cm线。复用control末次任务3/3通过但Tracking仍失败，不能把control登记成最终方案。

统一按gamma0.999重评分，G1末次真实回报比control低14.16–20.14；自身gamma下Critic偏差却达约+89–90，名义每条839/839个真实状态超过有限时域理论价值上界。最后一步物理Bellman残差对frame0估值误差的贡献已核对，但这不是控制方向的独立因果证明。中期严重退化在末次部分恢复，完整中期/终点记录均保留。详见[G1最终报告](../../outputs/hoi/stability_20261117/discount_screen/REPORT.md)。

R0、R2-E局部事件干预、R2-D及本轮V4/G1筛选均已实施；没有正在运行的本轮训练，不假称完整退化问题已解决。下一阶段先固定Actor核验真实终点目标迁移与控制方向，再据证据登记Actor训练，避免直接叠加已失败开关。≥10000新增Actor完整训练、三训练seed及best/final验收尚未完成；保持World Model路线，不使用PPO。
