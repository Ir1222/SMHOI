# 慢TD target独立对照

状态：TD-only已完成500更新及两次最终重复，未通过；下一项Actor使用target的独立500更新对照已选定。共同原5000完整状态、C1覆盖、survival Huber、MC权重0.25和间隔250均保留，只新增TD target tau=.005。每个成功Actor更新推进一次EMA，Actor仍使用online Critic。新完整保存周期是25000环境iterations，当前短筛内没有中途完整保存触发差异。

逐更新日志已经核查：前250次Actor更新对应250次target更新，`td_uses_target_critic=true`、`actor_uses_target_critic=false`。这验证本次实际运行开关，没有把预备配置当作已执行实验。

## +250中期物理结果

seed0完成839步、稳定放置且任务通过，双手召回99.66%。Box均差6.86cm、p95 15.69cm、最终9.39cm，较匹配MC/+250掉箱（Box均差31.90cm、最终61.35cm）明显改善。

Robot均差21.07cm、p95 74.54cm，仍不达tracking门槛。阶段分解：搬运Root均差5.95cm、放置5.47cm，返回却50.70cm；整段均差掩盖了尾段偏移。Critic物理回报RMSE=6.801，不能因为物体放稳就声称Critic校准解决。

继续到+500再做重复评估；没有提前接受或淘汰，也没有修改早停/最终门槛。P5较低Actor基础LR的两个备用spec已准备，等待本对照结论后选择，当前都未执行。


## +500最终结果：Robot失稳，未接受

|重复|实际步数|结果|仅已运行段Root mean/p95 cm|仅已运行段Box mean/p95/last cm|双手召回|
|---|---:|---|---:|---:|---:|
|seed0|781|robot_failure|11.44 / 41.27|3.75 / 9.28 / 3.29|99.66%|
|seed1|779|robot_failure|13.68 / 40.16|5.42 / 12.47 / 7.22|99.31%|

这不是839步全任务精度，`last`也不是成功完成放置后的最终任务指标。两次均在返回阶段提前失败，不接受为长训候选，按照原后检条件没有再追加seed2/validation_00。

[实际MC训练缓存拟合](target_td_cache_fit/cache_fit.json)：最终online Critic对旧2034批RMSE仅0.096，而对当前2284训练批RMSE6.479；EMA target分别2.373与6.570，不能称慢target本身已校准。当前训练采集也出现失败，frame0运行794步、frame490运行287步。增强后的诊断显式加载保存的online和target模型，结束逐张量验证所有模型不变，没有优化或物理步。

按P4原计划继续一项独立对照：Actor的末端价值也使用同一EMA target，保留对输入状态的梯度；从共同原5000重新开始500更新。它检验较慢的价值梯度是否有帮助，而不是因为EMA数值校准较好。若仍无收益，则不默认保留target进入P5。选择和限制见[P4_TARGET_TD_DECISION.json](P4_TARGET_TD_DECISION.json)。

中期返回偏移视频：[+250实际保存状态](video_target_td_u250_seed0/rollout.mp4)，800×600、25fps、421帧；末帧Root误差80.8cm，Box9.4cm。无新增控制步。


在线与EMA的实际评估值也已在同一保存轨迹上分别重算：`target_td_recorded_values/value_networks.json`。逐个状态使用与原recorder相同的batch=1形状，online预测与原记录最大差值为0，所有模型结束时逐张量不变。TD-only seed0失败轨迹上online/EMA RMSE分别5.552/5.586，最后动作前frame780的预测10.373/12.998，而实际仅剩的回报为0.0465。两个网络都没有正确反映临近的物理失败。

原`evaluate_suite`和`analyze_value_calibration`中的Critic数值来自online网络；下一项Actor使用target时，不能把该数值当作Actor实际使用的EMA校准。因此额外的冻结输入重算脚本会分别报告两个网络，不改变物理评估的执行过程或训练。


### Actor 同时使用 EMA：安全终止，不接受

该组只完成新增490次Actor更新（绝对计数2274），物理求解出现非有限值，安全guard在下一步执行中终止。完整记录见该组`failure.txt`和`failure_context.json`，没有+500 checkpoint或回放，不能把最后一次完整计数写成500。+250 seed0仅运行35/839步即Robot失败；低Box前缀误差不构成任务收益。最后记录的想象动作绝对值均值6.764、最大137.398，Critic loss3.934；动作是归一化控制单位，不是弧度或力矩。数值说明该候选存在明显发散，不足以从一次试验确认唯一触发链。

因此TD-only与Actor-target均不进入长训。下一项P5 L1使用无time、无target的MC分支，只将Actor基础LR由2e-4降至5e-5，同一原5000完整状态重开500更新。仍使用原验收标准和补充评估规则。
