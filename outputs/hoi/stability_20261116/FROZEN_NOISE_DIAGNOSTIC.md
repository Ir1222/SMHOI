# 固定Actor的动作噪声对照

Same frozen checkpoint and nominal initial state, two action-noise realizations per model. Existing noise-free controls reused. Not independent training seeds, not an estimate of robust success, not continuously changing training Actors.

|模型 / seed|执行噪声std|步数 / 任务|双手召回|Root mean / p95 cm|Box mean / p95 / final cm|
|---|---:|---|---:|---:|---:|
|MC / 0|0|839 / False|77.59%|9.06 / 16.63|4.80 / 13.74 / 2.93|
|MC / 0|0.1|839 / False|83.10%|8.62 / 18.81|4.66 / 17.32 / 1.64|
|MC / 1|0|839 / False|77.93%|10.85 / 20.18|5.46 / 13.98 / 5.03|
|MC / 1|0.1|839 / False|81.72%|7.21 / 16.28|4.94 / 14.04 / 4.24|
|C1 / 0|0|839 / True|99.66%|11.55 / 22.95|8.35 / 20.45 / 9.31|
|C1 / 0|0.1|839 / True|100.00%|11.79 / 22.92|8.42 / 22.13 / 8.32|
|C1 / 1|0|839 / True|99.66%|10.93 / 24.29|8.15 / 19.56 / 9.06|
|C1 / 1|0.1|839 / True|100.00%|12.49 / 25.65|7.82 / 22.17 / 6.16|

新增物理步3356，优化步0；四条均逐张量确认WM/Actor/Critic未变，执行噪声实际统计及SHA见 [JSON](FROZEN_NOISE_DIAGNOSTIC_RESULTS.json)。这些轨迹单列，不参与名义最佳模型表或Critic训练。

结论限于这四条预声明诊断：MC的双手接触提高3.79–5.52个百分点，但仍只有81.7–83.1%，任务均失败；C1从99.66%到100%，任务仍通过。MC的Box p95为17.32/14.04cm，没有达到12cm目标，不能把某些位置均值改善视为已修复。动作噪声对接触有影响，但在这两次冻结MC回放中没有复现训练原生carry状态约96%的接触表现。训练中的Actor版本变化、历史状态与其他分布差异仍未被这一试验隔离，不能把剩余差距全归因于其中一个因素。

seed1旧评估来自完整checkpoint，本次来自相同更新的紧凑checkpoint，整文件SHA不同。初次汇总因此拒绝输出结果；随后分别临时解压既有无损归档并验证原SHA，逐张量确认WM/Actor/Critic及配置/identity/features/更新计数完全一致。只有通过该模型身份核查后才配对汇总。临时解压文件已自动移除，原归档未变；详见JSON中的`model_identity_audit`。
