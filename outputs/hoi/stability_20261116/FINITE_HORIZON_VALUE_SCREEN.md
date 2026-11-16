# H1：有限时域价值参数化短筛

计划见[P4_FINITE_HORIZON_VALUE_PLAN.json](P4_FINITE_HORIZON_VALUE_PLAN.json)，先于实现提交。对照为 `v1_c1_time_mc_fork_seed0_u500`，新候选 `h1_time_mc_horizon_fork_seed0_u500`。目前实现和数值验证完成，正式物理结果待采集。

所有Critic调用统一输出 `V=(1-gamma**T)*U_theta`。T=归一化剩余参考时间×839，gamma=0.99；U为无约束原网络。这个因子在已知自然终点为0，对提前物理失败没有预知能力。物理MC targets仍是原奖励单位的实测折扣回报，训练不除以临近末帧的小因子；没有改变真实reward或终止规则。

原5000完整状态的网络、Adam及物理/Replay状态保留；新增time权重列和对应Adam矩为0。U继承旧网络意味着迁移时V有意改变，`experiment_fork.json`显式记录 `value_function_preserved=false`。普通resume仍逐项校验配置，禁止悄悄关闭此参数化；旧版本默认关闭的前向、初始化权重和RNG均保持不变。固定参考与gamma属于既有恢复契约。

数值验证共57个不同测试案例通过：核心套件49项，扩大CLI参数组合后CLI/监督14项（其中6项CLI已在核心套件测试）。覆盖正/负恒奖励的有限几何和、自然终点值和网络参数梯度为0、物理状态输入Jacobian按因子缩放（time导数包含额外乘积项）、物理与想象H+1时间对齐、MC原单位监督、EMA复制/更新、无未来失败时间泄漏、默认兼容及迁移/恢复拒绝。新测试最初漏传独立xi输入，修正测试调用后通过，生产逻辑没有因该测试失败而改变。

原time+MC使用较早冻结源码。新源码中此前增加的行为约束和WM失败采样均明确关闭，相关默认兼容已测；H1不继承失败A1的teacher。完整checkpoint周期设为25000属于已有磁盘管理设置，250 Actor评估及最终完整保存不变，不作为学习变量。

500新Actor更新仅为一个训练seed的筛选。验收门槛、最终两次名义、至少一次task通过才追加seed2/validation_00的规则不变。未使用final_test，不自动推广最佳模型。

启动后的实际config逐叶核查完成：[h1_matched_config_audit.json](h1_matched_config_audit.json)。与time+MC仅5处不同：run名称、完整保存周期、默认关闭teacher、默认关闭WM失败采样，以及开启H1；两种完整保存周期在本段5000→6249都不会触发周期保存。分叉日志确认raw Critic/Adam保留且价值函数变化明确记录。

初次真实训练采集（新增Actor=1，绝对1785）已作冻结缓存复核：1188条原单位MC目标的RMSE=1.232；frame0完整轨迹最后50帧平均bias=−0.0756、RMSE=0.0848，frame490分段轨迹最后50帧bias=0.6101、RMSE=0.6750。证据：[h1_initial_cache_fit/cache_fit.json](h1_initial_cache_fit/cache_fit.json)。探针只重建输入和预测，模型逐张量未变，新增物理/优化步均0；这些是训练角色数据，不是验证成绩。它确认实际保存模型和MC路径使用了新价值单位，不能替代+250/+500物理验收或证明长期校准。

## +250中期，seed0

完整839步但任务失败，双手召回100%；Root mean/p95=10.26/30.73cm，Box mean/p95/final=17.96/55.17/55.17cm，未稳定放到目标位置。身体相对位置/姿态、关节、Box姿态与速度存在次级退化，见[h1_horizon_u250_secondary.json](h1_horizon_u250_secondary.json)。监督器记录第一次严重退化（final Box>30cm），按预先patience=2继续本段，不提前挑选checkpoint。

与此同时，价值整体RMSE=1.413，return阶段RMSE=0.271，最后50帧bias=0.153、RMSE=0.170；frame838预测0.11328，实际余下一步奖励0.10580。见[h1_horizon_u250_calibration.json](h1_horizon_u250_calibration.json)。这说明实际末段标量校准与物理放置失败可以同时发生，不能把原时域偏差视为充分根因，也不能仅凭改善校准接受候选。+500尚未完成，保留其可能恢复或继续恶化的不确定性。

中期保存轨迹视频：`video_h1_horizon_u250_seed0/rollout.mp4`，800×600、25fps、421帧、16.84秒，零新物理步。末帧图确认Box位于目标台面外，Root末帧XY误差38.1cm；不是仅数值阈值导致的失败标签。
