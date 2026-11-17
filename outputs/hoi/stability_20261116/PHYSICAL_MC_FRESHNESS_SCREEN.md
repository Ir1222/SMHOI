# M2：真实MC刷新间隔与缓存年龄短筛

状态：500次新增Actor更新及后检查完成；最终两次任务均失败，拒绝长训。计划与预算：[PHYSICAL_MC_FRESHNESS_PLAN.json](PHYSICAL_MC_FRESHNESS_PLAN.json)；实际spec：`planned_specs/m2_time_mc_fresh_fork_seed0_u500.json`。实现`c6f5144`，登记`ee9c037`，冻结源码`source_mc_freshness`。原best未替换。

对照为`v1_c1_time_mc_fork_seed0_u500`，同一原5000完整状态（Actor1784），500新Actor更新。唯一启用的学习变化为MC采集间隔与最大年龄250→50，MC权重0.25、starts0/490、每批256、原20 Critic minibatch不变。保留time输入，H1输出缩放、teacher、target、WM失败采样均关闭。实际配置差异已核查：[m2_matched_config_audit.json](m2_matched_config_audit.json)。完整checkpoint周期差异在本短段不会触发周期保存，不改变段末完整保存。

32个不同相关测试通过，包含CLI显式覆盖/省略继承/无效值、数据年龄50边界、不能用未来策略数据，以及从继承Actor1784计数的1/50/100更新采集边界；测试没有执行真实物理或优化器更新。

[首个更新模型比对](m2_initial_model_parity.json)显示M2与历史time+MC不是逐位相同：WM/Actor/Critic参数最大绝对差分别约6.10e-4/9.32e-5/3.04e-3，结构、固定buffers和优化计数一致。WM首步平均loss为0.621666与0.621856；H1与M2在尚未执行首个Actor更新之前的WM更新结果也有差异。未据此判定唯一来源；配置核对和默认开关单测不能证明GPU原生物理与后续学习路径逐位可复现。此处如实保留，不能把一个训练seed的差异冒充严格确定性因果证据。最终多训练seed要求不变。

最多11批MC、13068额外物理步；实际完成长度与使用批次另记。最后一批仍在第500次更新后采集，不参与本段权重。更频繁刷新不等于严格on-policy，且有额外数据和墙钟开销。

最终两次名义评估；至少一次任务通过才追加seed2及validation_00。所有原任务、tracking、次级非退化和长期验证门槛不变；不使用final_test、不自动推广。

## 完成结果与拒绝决策

| 评估 | Root mean / p95（cm） | Box mean / p95 / final（cm） | 双手接触召回率 | 任务 |
|---|---:|---:|---:|---|
| +250 / seed0 | 43.12 / 135.89 | 147.79 / 266.69 / 266.69 | 9.31% | 失败 |
| +500 / seed0 | 84.00 / 179.34 | 173.87 / 318.89 / 318.89 | 0% | 失败 |
| +500 / seed1 | 97.45 / 206.89 | 191.89 / 340.29 / 340.29 | 0% | 失败 |

三条均运行839步；clip_end并不意味着抓取、搬运、放置成功。监督器完成500更新后记录stopped_for_regression；未追加seed2、validation_00或final_test。主训练5,115,904个物理步，11批额外MC共11,732步，部分回合提前失败所以少于最大13,068步。最后Actor2284批771步在最后更新之后采集，没有用于本段学习。

最终Critic对最近已用2234缓存的RMSE为0.15785，对当前2284新采集数据为4.14070。标准完整评估的价值RMSE为2.40042/3.12583，最后50步平均高估2.43016/2.31988。这些轨迹来源不同，不能混成同一指标。缓存更频繁刷新仍未解决缓存拟合与当前策略泛化的差距，也没有改善真实任务；不能据单seed断言唯一失效原因。

决策见[PHYSICAL_MC_FRESHNESS_DECISION.json](PHYSICAL_MC_FRESHNESS_DECISION.json)。后检查见[m2_time_mc_fresh_fork_postchecks_complete.json](m2_time_mc_fresh_fork_postchecks_complete.json)、[价值诊断](m2_time_mc_fresh_fork_calibration.json)、[次级指标](m2_time_mc_fresh_fork_secondary.json)、[缓存拟合](m2_final_cache_fit/cache_fit.json)。视频由已记录轨迹导出，无新物理步，800×600、25fps、421帧。

最终完整状态已无损归档为 `logs/hoi_stability_20261116/m2_time_mc_fresh_fork_seed0_u500/hoi_0006249.pt.zst`。解压原始SHA256为 `6ef15ddb78866d10e2f809c95031bf64f70a43cd65e180ae9da75d9726bae779`，归档sidecar记录逐字节回验通过；紧凑评估权重仍保留。原best与原5000/10000未改动。
