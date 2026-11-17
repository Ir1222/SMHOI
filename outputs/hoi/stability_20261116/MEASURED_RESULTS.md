# 稳定性实验实测汇总

状态：短筛进行中；未产生通过长期验收的新最优模型。所有行均为 frame-0 完整起点；提前失败计为失败。

重建训练状态的 B0/S1/S2 与完整状态分叉的 B0F/S1F/S2F 分开比较；C1及后续候选同样按initialize/fork分别比较。每条轨迹是一次重复，不能将帧数当作独立样本量。监督器目录中的actor编号为绝对计数，表中另列本段新增更新。

| 模型/更新/seed | 本段新增Actor | 步数 | 任务门槛 | Root mean / p95 (cm) | Box mean / p95 / final (cm) |
|---|---:|---:|---|---:|---:|
| [baseline_eval_10000_seed0](baseline_eval_10000_seed0/evaluation.json) | 见名称 | 839 | 通过 | 39.59 / 154.99 | 7.61 / 21.17 / 6.77 |
| [baseline_eval_10000_seed1](baseline_eval_10000_seed1/evaluation.json) | 见名称 | 839 | 通过 | 42.98 / 172.29 | 7.45 / 21.10 / 6.04 |
| [baseline_eval_10000_seed2](baseline_eval_10000_seed2/evaluation.json) | 见名称 | 839 | 未通过 | 61.01 / 168.45 | 75.51 / 143.71 / 143.69 |
| [baseline_eval_5000_seed2](baseline_eval_5000_seed2/evaluation.json) | 见名称 | 839 | 未通过 | 23.77 / 65.70 | 9.41 / 21.66 / 11.40 |
| [b0_u250_eval_seed0](b0_u250_eval_seed0/evaluation.json) | 见名称 | 839 | 未通过 | 44.61 / 109.16 | 43.29 / 90.56 / 90.56 |
| [b0_u500_eval_seed0](b0_u500_eval_seed0/evaluation.json) | 见名称 | 735 | 未通过 | 58.43 / 136.28 | 168.76 / 334.87 / 334.87 |
| [b0_u500_eval_seed1](b0_u500_eval_seed1/evaluation.json) | 见名称 | 839 | 未通过 | 103.60 / 263.17 | 217.59 / 385.75 / 385.75 |
| [s1_u250_eval_seed0](s1_u250_eval_seed0/evaluation.json) | 见名称 | 839 | 未通过 | 39.91 / 129.98 | 24.26 / 65.63 / 65.63 |
| [s1_u500_eval_seed0](s1_u500_eval_seed0/evaluation.json) | 见名称 | 839 | 未通过 | 41.24 / 137.90 | 63.81 / 147.93 / 147.93 |
| [s1_u500_eval_seed1](s1_u500_eval_seed1/evaluation.json) | 见名称 | 595 | 未通过 | 26.78 / 75.36 | 29.95 / 98.24 / 101.98 |
| [s2_u250_eval_seed0](s2_u250_eval_seed0/evaluation.json) | 见名称 | 839 | 通过 | 10.88 / 21.56 | 5.94 / 19.70 / 6.47 |
| [s2_u250_eval_seed1](s2_u250_eval_seed1/evaluation.json) | 见名称 | 839 | 通过 | 9.60 / 20.95 | 6.34 / 19.93 / 7.26 |
| [s2_u250_eval_seed2](s2_u250_eval_seed2/evaluation.json) | 见名称 | 839 | 通过 | 11.70 / 21.46 | 6.92 / 19.76 / 8.48 |
| [s2_u500_eval_seed0](s2_u500_eval_seed0/evaluation.json) | 见名称 | 839 | 未通过 | 19.25 / 57.81 | 19.83 / 58.07 / 58.07 |
| [s2_u500_eval_seed1](s2_u500_eval_seed1/evaluation.json) | 见名称 | 839 | 通过 | 12.22 / 30.24 | 7.19 / 19.11 / 6.02 |
| [s2_u500_eval_seed2](s2_u500_eval_seed2/evaluation.json) | 见名称 | 839 | 未通过 | 17.55 / 54.70 | 19.23 / 55.47 / 55.47 |
| [b0f_u250_eval_seed0](b0f_u250_eval_seed0/evaluation.json) | 见名称 | 839 | 未通过 | 24.00 / 82.09 | 23.78 / 62.65 / 62.65 |
| [b0f_u500_eval_seed0](b0f_u500_eval_seed0/evaluation.json) | 见名称 | 797 | 未通过 | 78.00 / 196.39 | 171.98 / 346.21 / 429.37 |
| [b0f_u500_eval_seed1](b0f_u500_eval_seed1/evaluation.json) | 见名称 | 839 | 未通过 | 91.14 / 177.87 | 192.29 / 342.01 / 342.01 |
| [s1f_u250_eval_seed0](s1f_u250_eval_seed0/evaluation.json) | 见名称 | 839 | 未通过 | 33.18 / 98.71 | 32.21 / 79.77 / 79.77 |
| [s1f_u500_eval_seed0](s1f_u500_eval_seed0/evaluation.json) | 见名称 | 839 | 未通过 | 29.73 / 105.16 | 22.31 / 71.96 / 70.09 |
| [s1f_u500_eval_seed1](s1f_u500_eval_seed1/evaluation.json) | 见名称 | 839 | 未通过 | 29.09 / 119.90 | 22.95 / 61.44 / 59.82 |
| [s2f_u250_eval_seed0](s2f_u250_eval_seed0/evaluation.json) | 见名称 | 839 | 未通过 | 24.75 / 57.45 | 46.70 / 109.77 / 109.77 |
| [s2f_u250_eval_seed1](s2f_u250_eval_seed1/evaluation.json) | 见名称 | 839 | 未通过 | 21.69 / 52.45 | 40.55 / 90.30 / 90.30 |
| [s2f_u250_eval_seed2](s2f_u250_eval_seed2/evaluation.json) | 见名称 | 839 | 未通过 | 21.74 / 57.51 | 41.11 / 89.67 / 88.76 |
| [s2f_u500_eval_seed0](s2f_u500_eval_seed0/evaluation.json) | 见名称 | 839 | 未通过 | 12.14 / 26.15 | 9.61 / 27.67 / 9.56 |
| [s2f_u500_eval_seed1](s2f_u500_eval_seed1/evaluation.json) | 见名称 | 839 | 未通过 | 12.80 / 26.37 | 10.08 / 27.66 / 10.01 |
| [s2f_u500_eval_seed2](s2f_u500_eval_seed2/evaluation.json) | 见名称 | 839 | 未通过 | 12.72 / 25.41 | 10.30 / 28.81 / 10.05 |
| [baseline_score_5000_seed0](baseline_score_5000_seed0/tracking.json) | 见名称 | 839 | 未通过 | 22.82 / 61.00 | 8.94 / 22.02 / 9.90 |
| [baseline_score_5000_seed1](baseline_score_5000_seed1/tracking.json) | 见名称 | 839 | 未通过 | 23.10 / 65.12 | 8.53 / 23.56 / 8.83 |
| [a1_c1_mc_behavior_fork_seed0_u500/actor_0002034_seed0](a1_c1_mc_behavior_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 12.45 / 23.24 | 8.70 / 30.34 / 4.26 |
| [a1_c1_mc_behavior_fork_seed0_u500/actor_0002284_seed0](a1_c1_mc_behavior_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 未通过 | 21.57 / 70.65 | 23.59 / 66.23 / 66.23 |
| [a1_c1_mc_behavior_fork_seed0_u500/actor_0002284_seed1](a1_c1_mc_behavior_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 未通过 | 19.85 / 58.71 | 24.06 / 63.54 / 63.54 |
| [c1_fork_seed0_u500/actor_0002034_seed0](c1_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 29.18 / 107.56 | 32.11 / 97.60 / 97.60 |
| [c1_fork_seed0_u500/actor_0002284_seed0](c1_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 通过 | 11.55 / 22.95 | 8.35 / 20.45 / 9.31 |
| [c1_fork_seed0_u500/actor_0002284_seed1](c1_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 通过 | 10.93 / 24.29 | 8.15 / 19.56 / 9.06 |
| [c1_fork_u500_eval_seed2](c1_fork_u500_eval_seed2/evaluation.json) | 500 | 839 | 通过 | 11.61 / 23.52 | 8.19 / 19.61 / 9.07 |
| [c1_initialize_seed0_u500/actor_0000250_seed0](c1_initialize_seed0_u500/actor_0000250_seed0/evaluation.json) | 250 | 433 | 未通过 | 16.38 / 64.50 | 14.06 / 92.21 / 86.49 |
| [c1_initialize_seed0_u500/actor_0000500_seed0](c1_initialize_seed0_u500/actor_0000500_seed0/evaluation.json) | 500 | 839 | 未通过 | 22.89 / 52.48 | 25.41 / 65.60 / 65.60 |
| [c1_initialize_seed0_u500/actor_0000500_seed1](c1_initialize_seed0_u500/actor_0000500_seed1/evaluation.json) | 500 | 839 | 未通过 | 13.29 / 25.88 | 9.64 / 26.20 / 9.24 |
| [c2_fork_seed0_u500/actor_0002034_seed0](c2_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 41.56 / 112.08 | 34.99 / 80.60 / 80.60 |
| [c2_fork_seed0_u500/actor_0002284_seed0](c2_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 通过 | 12.06 / 35.09 | 5.51 / 15.82 / 4.14 |
| [c2_fork_seed0_u500/actor_0002284_seed1](c2_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 通过 | 10.84 / 31.31 | 6.91 / 16.92 / 8.15 |
| [c2_fork_u500_eval_seed2](c2_fork_u500_eval_seed2/evaluation.json) | 500 | 839 | 通过 | 11.02 / 33.14 | 6.97 / 16.98 / 8.34 |
| [h1_time_mc_horizon_fork_seed0_u500/actor_0002034_seed0](h1_time_mc_horizon_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 10.26 / 30.73 | 17.96 / 55.17 / 55.17 |
| [h1_time_mc_horizon_fork_seed0_u500/actor_0002284_seed0](h1_time_mc_horizon_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 未通过 | 9.03 / 20.83 | 20.48 / 63.68 / 63.68 |
| [h1_time_mc_horizon_fork_seed0_u500/actor_0002284_seed1](h1_time_mc_horizon_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 未通过 | 14.66 / 36.89 | 20.21 / 63.93 / 63.93 |
| [l1_c1_mc_fork_seed0_u500/actor_0002034_seed0](l1_c1_mc_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 通过 | 13.30 / 29.37 | 5.15 / 14.08 / 4.56 |
| [l1_c1_mc_fork_seed0_u500/actor_0002284_seed0](l1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 未通过 | 14.35 / 37.55 | 5.57 / 12.85 / 5.14 |
| [l1_c1_mc_fork_seed0_u500/actor_0002284_seed1](l1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 未通过 | 13.77 / 38.02 | 6.39 / 13.36 / 7.48 |
| [m2_time_mc_fresh_fork_seed0_u500/actor_0002034_seed0](m2_time_mc_fresh_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 43.12 / 135.89 | 147.79 / 266.69 / 266.69 |
| [m2_time_mc_fresh_fork_seed0_u500/actor_0002284_seed0](m2_time_mc_fresh_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 未通过 | 84.00 / 179.34 | 173.87 / 318.89 / 318.89 |
| [m2_time_mc_fresh_fork_seed0_u500/actor_0002284_seed1](m2_time_mc_fresh_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 未通过 | 97.45 / 206.89 | 191.89 / 340.29 / 340.29 |
| [s3_c1_frozen_starts_fork_seed0_u500/actor_0002034_seed0](s3_c1_frozen_starts_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 36.03 / 97.21 | 39.58 / 84.30 / 84.30 |
| [s3_c1_frozen_starts_fork_seed0_u500/actor_0002284_seed0](s3_c1_frozen_starts_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 未通过 | 23.18 / 72.94 | 24.61 / 85.82 / 85.82 |
| [s3_c1_frozen_starts_fork_seed0_u500/actor_0002284_seed1](s3_c1_frozen_starts_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 通过 | 15.69 / 38.54 | 6.81 / 15.33 / 6.67 |
| [s3_c1_frozen_starts_fork_u500_eval_seed2](s3_c1_frozen_starts_fork_u500_eval_seed2/evaluation.json) | 500 | 839 | 未通过 | 28.26 / 87.94 | 22.75 / 65.43 / 65.43 |
| [v1_c1_mc_fork_seed0_u500/actor_0002034_seed0](v1_c1_mc_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 21.96 / 62.69 | 31.90 / 67.43 / 61.35 |
| [v1_c1_mc_fork_seed0_u500/actor_0002284_seed0](v1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 未通过 | 9.06 / 16.63 | 4.80 / 13.74 / 2.93 |
| [v1_c1_mc_fork_seed0_u500/actor_0002284_seed1](v1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 未通过 | 10.85 / 20.18 | 5.46 / 13.98 / 5.03 |
| [v1_c1_mc_fork_u500_eval_seed2](v1_c1_mc_fork_u500_eval_seed2/evaluation.json) | 500 | 839 | 未通过 | 10.57 / 21.85 | 4.99 / 13.64 / 3.68 |
| [v1_c1_time_mc_fork_seed0_u500/actor_0002034_seed0](v1_c1_time_mc_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 29.33 / 91.67 | 28.12 / 86.75 / 86.75 |
| [v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed0](v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 通过 | 16.27 / 44.40 | 6.89 / 13.26 / 10.07 |
| [v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed1](v1_c1_time_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 通过 | 16.15 / 45.19 | 6.24 / 11.52 / 9.34 |
| [v1_c1_time_mc_fork_u500_eval_seed2](v1_c1_time_mc_fork_u500_eval_seed2/evaluation.json) | 500 | 839 | 通过 | 15.37 / 50.01 | 6.42 / 13.04 / 8.98 |
| [v2_c1_mc_target_actor_fork_seed0_u500/actor_0002034_seed0](v2_c1_mc_target_actor_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 35 | 未通过 | 9.98 / 22.30 | 1.00 / 1.11 / 1.01 |
| [v2_c1_mc_target_td_fork_seed0_u500/actor_0002034_seed0](v2_c1_mc_target_td_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 通过 | 21.07 / 74.54 | 6.86 / 15.69 / 9.39 |
| [v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed0](v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 781 | 未通过 | 11.44 / 41.27 | 3.75 / 9.28 / 3.29 |
| [v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed1](v2_c1_mc_target_td_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 779 | 未通过 | 13.68 / 40.16 | 5.42 / 12.47 / 7.22 |
| [v3_c1_time_fork_seed0_u500/actor_0002034_seed0](v3_c1_time_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 17.47 / 51.07 | 30.32 / 98.52 / 98.52 |
| [v3_c1_time_fork_seed0_u500/actor_0002284_seed0](v3_c1_time_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 通过 | 9.56 / 18.82 | 7.77 / 19.95 / 9.14 |
| [v3_c1_time_fork_seed0_u500/actor_0002284_seed1](v3_c1_time_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 通过 | 11.30 / 24.96 | 7.22 / 18.54 / 8.11 |
| [v3_c1_time_fork_u500_eval_seed2](v3_c1_time_fork_u500_eval_seed2/evaluation.json) | 500 | 839 | 通过 | 11.33 / 24.96 | 7.22 / 18.54 / 8.11 |
| [w1_c1_mc_fork_seed0_u500/actor_0002034_seed0](w1_c1_mc_fork_seed0_u500/actor_0002034_seed0/evaluation.json) | 250 | 839 | 未通过 | 32.00 / 96.01 | 22.01 / 54.18 / 54.18 |
| [w1_c1_mc_fork_seed0_u500/actor_0002284_seed0](w1_c1_mc_fork_seed0_u500/actor_0002284_seed0/evaluation.json) | 500 | 839 | 未通过 | 31.61 / 102.32 | 24.12 / 60.41 / 60.41 |
| [w1_c1_mc_fork_seed0_u500/actor_0002284_seed1](w1_c1_mc_fork_seed0_u500/actor_0002284_seed1/evaluation.json) | 500 | 839 | 未通过 | 32.87 / 99.52 | 32.07 / 92.55 / 92.55 |

![短筛训练损失与实际跟踪](figures/short_screen.png)

## 解读边界

- 原5000虽然是优秀相对基线，但已测三次搬运最大误差均略超过预先固定的30cm过程门槛，且Root/Box tracking未达到计划目标；最终稳定放置单列保留。
- B0/S1在没有非有限异常和百万级Critic尖峰的情况下，也发生了明显物理退化。因此消除尖峰并不等于解决策略退化；初始化扰动、完整任务覆盖、价值梯度和模型误差需要继续分开检验。
- 不同策略各自轨迹上的Critic RMSE或WM误差同时受状态分布影响；不能跨策略直接把更低的误差归为模型变好。
- 旧Critic也不是物理真值：它对已经改善的S2/250仍偏好旧Actor。交叉排序仅是局部诊断，不能据此认定所有新价值反馈都错误。
- 单个扰动样本只用于确认评估链路，不计入名义表，也不足以估计总体泛化成功率。

额外的身体/关节/Box姿态速度非退化门槛见 `docs/hoi/tracking_nonregression_20261117.json`；已有tracking-v1分数不因此重写。

完整逐指标数据见 [measured_summary.json](measured_summary.json)。
