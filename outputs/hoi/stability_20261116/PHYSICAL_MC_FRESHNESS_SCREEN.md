# M2：真实MC刷新间隔与缓存年龄短筛

状态：已启动，等待物理结果。计划与预算：[PHYSICAL_MC_FRESHNESS_PLAN.json](PHYSICAL_MC_FRESHNESS_PLAN.json)；实际spec：`planned_specs/m2_time_mc_fresh_fork_seed0_u500.json`。实现`c6f5144`，登记`ee9c037`，冻结源码`source_mc_freshness`。原best未替换。

对照为`v1_c1_time_mc_fork_seed0_u500`，同一原5000完整状态（Actor1784），500新Actor更新。唯一启用的学习变化为MC采集间隔与最大年龄250→50，MC权重0.25、starts0/490、每批256、原20 Critic minibatch不变。保留time输入，H1输出缩放、teacher、target、WM失败采样均关闭。实际配置差异已核查：[m2_matched_config_audit.json](m2_matched_config_audit.json)。完整checkpoint周期差异在本短段不会触发周期保存，不改变段末完整保存。

32个不同相关测试通过，包含CLI显式覆盖/省略继承/无效值、数据年龄50边界、不能用未来策略数据，以及从继承Actor1784计数的1/50/100更新采集边界；测试没有执行真实物理或优化器更新。

[首个更新模型比对](m2_initial_model_parity.json)显示M2与历史time+MC不是逐位相同：WM/Actor/Critic参数最大绝对差分别约6.10e-4/9.32e-5/3.04e-3，结构、固定buffers和优化计数一致。WM首步平均loss为0.621666与0.621856；H1与M2在尚未执行首个Actor更新之前的WM更新结果也有差异。未据此判定唯一来源；配置核对和默认开关单测不能证明GPU原生物理与后续学习路径逐位可复现。此处如实保留，不能把一个训练seed的差异冒充严格确定性因果证据。最终多训练seed要求不变。

最多11批MC、13068额外物理步；实际完成长度与使用批次另记。最后一批仍在第500次更新后采集，不参与本段权重。更频繁刷新不等于严格on-policy，且有额外数据和墙钟开销。

最终两次名义评估；至少一次任务通过才追加seed2及validation_00。所有原任务、tracking、次级非退化和长期验证门槛不变；不使用final_test、不自动推广。
