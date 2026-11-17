# 原10000名义重复补测

模型：原`hoi_refined_anchor_v2_6h_continuous/hoi_0010000.pt`，匹配原源码。seed1为前轮，seed0/2本轮新增。全部frame0、839步、无动作/观测噪声；额外1678真实物理步、零训练。

| seed | 任务 | Root mean/p95 cm | Box mean/p95/final cm | 双手召回 |
|---|---|---|---|---|
| 0 | True | 39.59/154.99 | 7.61/21.17/6.77 | 92.1% |
| 1 | True | 42.98/172.29 | 7.45/21.10/6.04 | 93.1% |
| 2 | False | 61.01/168.45 | 75.51/143.71/143.69 | 7.6% |

seed2掉箱，最终Box误差143.69cm。不能把seed1的Box表现代表所有播放。seed1/2初始state、xi、previous action及首动作逐张量一致；首个next_state最大差异1.43e-6，此后差异累积，在frame约159达到状态某一分量0.1。状态包含不同单位，0.1不能解释成10cm。此证据支持闭环对小差异敏感，但没有独立隔离GPU并行数值差异等具体来源。seed不同不代表不同物理初态，不能将3次当独立扰动鲁棒率估计。

证据：[汇总](BASELINE10000_REPEAT_SUMMARY.json)、[逐字段初态与分歧检查](BASELINE10000_REPEAT_DIFFERENCES.json)。原best登记保持不变。
