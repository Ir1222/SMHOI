# S3：冻结完整策略起点混合短筛结果

结论：**不进入长训，不替换best**。保持WM-based Actor；仅将C1的25%共享Actor/Critic想象起点换成冻结策略完整真实轨迹。WM监督数据、奖励、H16和LR保持原设置。

| 新增Actor / 评估 | 任务 | Root mean/p95(cm) | Box mean/p95/final(cm) | 双手召回 |
|---|---|---|---|---|
| 250 / seed0 | 失败 | 36.03/97.21 | 39.58/84.30/84.30 | 100.0% |
| 500 / seed0 | 失败 | 23.18/72.94 | 24.61/85.82/85.82 | 96.9% |
| 500 / seed1 | 通过 | 15.69/38.54 | 6.81/15.33/6.67 | 97.9% |
| 500 / seed2 | 失败 | 28.26/87.94 | 22.75/65.43/65.43 | 96.6% |
| 500 / validation00 | 通过 | 19.99/62.04 | 7.91/17.78/8.23 | 97.6% |

所有行均走满839步，但完成长度不等于成功。最终名义1/3通过，validation00通过任务但未过tracking；全部未过tracking。250与500/seed0连续严重退化，因此监督器记为stopped_for_regression；**实际仍完成全部500新增Actor，并完成最终seed1及条件补测**，不是提前停止在250。

Critic最大Huber minibatch loss约0.336，最大原始MSE约3.052，所有target最小约−2.787、最大约21.834；没有原实验的百万级负目标，仍有严重物理退化。它说明极端尖峰不是策略退化的必要条件，不能证明原尖峰无害，也不能跨不同损失函数比较loss绝对值。

训练新增5,115,904个环境transition，额外训练采集5034步，独立评估4195步。前4195条采集记录被使用，共510976次有放回起点抽取；最后839条在第500次更新后采集，尚未影响最终模型。共享Actor/Critic批受影响，不能声称只改变Actor。训练/评估/验证数据没有混用，final_test未运行。

完整状态3,356,260,385bytes已无损归档为1,349,931,787bytes，SHA逐字节回验通过；紧凑250/500模型保留可播放。见[S3_POSTCHECK_COMPLETION](S3_POSTCHECK_COMPLETION.json)。

[完整结果](S3_SCREEN_DECISION.json)、[解析配置差异](S3_RESOLVED_CONFIG_DIFF.json)、[预登记配置](planned_specs/s3_c1_frozen_starts_fork_seed0_u500.json)、[GPU恢复检查](S3_GPU_SOFTWARE_CHECKS.json)。

初版GPU软件检查发现frozen starts缺少remaining_steps，修复后实际混合及严格恢复通过；该软件故障与正式短筛的质量失败分开记录。79项相关测试先通过，修复后63项相关回归通过；3项报表测试通过。

用户最新要求把原始尖峰的具体因果定位放到优先位置。下一步参见[支撑台与因果缺口说明](../../../docs/hoi/SUPPORT_SIZE_AND_CAUSAL_GAPS_20261117.md)，不继续盲目累加采样/损失开关。
