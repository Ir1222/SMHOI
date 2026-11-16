# 慢TD target独立对照

状态：`v2_c1_mc_target_td_fork_seed0_u500`正在训练，最终500更新结果未出。共同原5000完整状态、C1覆盖、survival Huber、MC权重0.25和间隔250均保留，只新增TD target tau=.005。每个成功Actor更新推进一次EMA，Actor仍使用online Critic。新完整保存周期是25000环境iterations，当前短筛内没有中途完整保存触发差异。

逐更新日志已经核查：前250次Actor更新对应250次target更新，`td_uses_target_critic=true`、`actor_uses_target_critic=false`。这验证本次实际运行开关，没有把预备配置当作已执行实验。

## +250中期物理结果

seed0完成839步、稳定放置且任务通过，双手召回99.66%。Box均差6.86cm、p95 15.69cm、最终9.39cm，较匹配MC/+250掉箱（Box均差31.90cm、最终61.35cm）明显改善。

Robot均差21.07cm、p95 74.54cm，仍不达tracking门槛。阶段分解：搬运Root均差5.95cm、放置5.47cm，返回却50.70cm；整段均差掩盖了尾段偏移。Critic物理回报RMSE=6.801，不能因为物体放稳就声称Critic校准解决。

继续到+500再做重复评估；没有提前接受或淘汰，也没有修改早停/最终门槛。P5较低Actor基础LR的两个备用spec已准备，等待本对照结论后选择，当前都未执行。
