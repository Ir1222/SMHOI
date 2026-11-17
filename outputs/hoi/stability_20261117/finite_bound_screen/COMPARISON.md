# V4训练配对实测汇总

本表按实际已生成文件汇总；pending不是完成，loss降低不是策略修复。每支一个训练随机流，seed0/1/2是冻结模型的重复rollout。原best不自动替换。

| 分支/快照 | 实际Actor | 步数 | 任务/Tracking | Root均值/p95 cm | Box均值/p95/最终 cm | 双手召回 |
|---|---:|---:|---|---:|---:|---:|
| control/actor_0002534_seed0 | 2534 | 839 | False/False | 11.23/31.38 | 21.24/59.19/59.19 | 99.31% |
| control/actor_0002784_seed0 | 2784 | 839 | True/False | 12.83/34.62 | 7.99/18.31/7.85 | 98.62% |
| control/actor_0002784_seed1 | 2784 | 839 | True/False | 12.79/35.76 | 7.91/18.31/7.70 | 98.62% |
| control/final_seed2 | 2784 | 839 | True/False | 17.71/63.94 | 8.33/18.74/8.73 | 98.62% |
| control/final_validation00 | 2784 | 839 | True/False | 17.93/62.65 | 8.33/19.72/8.22 | 98.62% |
| bounded/actor_0002534_seed0 | 2534 | 804 | False/False | 20.09/88.24 | 4.70/13.64/4.86 | 97.93% |
| bounded/actor_0002784_seed0 | 2784 | 839 | False/False | 19.22/68.97 | 24.22/67.05/67.05 | 100.00% |
| bounded/actor_0002784_seed1 | 2784 | 839 | False/False | 17.07/69.63 | 26.18/73.29/73.29 | 100.00% |
| bounded/final_seed2 | 2784 | 839 | False/False | 17.34/70.80 | 25.37/70.61/70.61 | 100.00% |
| bounded/final_validation00 | 2784 | 839 | False/False | 17.21/66.41 | 25.72/71.57/71.57 | 81.03% |

## 执行状态

- control: budget_complete；已记录500次policy更新。
- bounded: stopped_for_regression；已记录500次policy更新。

全部姿态、速度、接触、放置及原始loss/价值上界统计保留于[comparison.json](comparison.json)。
最终结论须结合真实预算和相对同期control的结果人工评估；短筛不能证明长训稳定。
