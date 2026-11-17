# G1与同期control实测

Reuse completed control. G0 uses different gammas and cannot rank the two policies; use fixed physical task/tracking metrics or rescore identical reward sequences. One training random stream; repeated evaluation seeds are not independent training seeds. No final_test or automatic promotion.

| 分支/快照 | 步数 | 任务/Tracking | Root均值/p95 cm | Box均值/p95/末次 cm | 双手召回 |
|---|---:|---|---:|---:|---:|
| control/actor_0002534_seed0 | 839 | False/False | 11.23/31.38 | 21.24/59.19/59.19 | 99.31% |
| control/actor_0002784_seed0 | 839 | True/False | 12.83/34.62 | 7.99/18.31/7.85 | 98.62% |
| control/actor_0002784_seed1 | 839 | True/False | 12.79/35.76 | 7.91/18.31/7.70 | 98.62% |
| control/final_seed2 | 839 | True/False | 17.71/63.94 | 8.33/18.74/8.73 | 98.62% |
| control/final_validation00 | 839 | True/False | 17.93/62.65 | 8.33/19.72/8.22 | 98.62% |
| g1/actor_0002534_seed0 | 839 | False/False | 65.78/129.66 | 211.97/355.86/355.86 | 0.00% |
| g1/actor_0002784_seed0 | 839 | False/False | 21.24/63.93 | 9.94/25.97/10.16 | 98.62% |
| g1/actor_0002784_seed1 | 839 | False/False | 29.80/88.76 | 16.25/58.25/58.25 | 99.66% |
| g1/final_seed2 | 839 | False/False | 29.97/89.69 | 19.55/65.21/65.21 | 98.62% |
| g1/final_validation00 | 839 | False/False | 89.62/221.04 | 190.39/336.93/336.93 | 0.00% |

提前终止的误差只覆盖已到达帧，不能当作完整任务成功。全部姿态/速度及预算见[comparison.json](comparison.json)。
